"""Encode a batch of independently qualified BF16 tensors into a GGUF pack."""
import ctypes
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import gguf
import numpy as np


def stamp(path):
    entry = os.stat(path)
    return entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns


def weights_for(matrix, name, width, experts=1):
    sums = matrix.get(name + ".in_sum2")
    counts = matrix.get(name + ".counts")
    if sums is None and counts is None:
        return None
    if (sums is None or counts is None or sums.n_elements != width * experts or counts.n_elements != experts
            or (experts > 1 and (list(sums.shape) != [width, experts] or list(counts.shape) != [1, experts]))
            or sums.tensor_type != gguf.GGMLQuantizationType.F32
            or counts.tensor_type != gguf.GGMLQuantizationType.F32):
        raise ValueError(f"Unsupported imatrix layout for {name}")
    values = sums.data.reshape(experts, width)
    counts_by_expert = counts.data.reshape(experts)
    if (not np.isfinite(counts_by_expert).all() or (counts_by_expert < 0).any()
            or (counts_by_expert.astype(np.float64) >= 2**63).any()):
        raise ValueError(f"Invalid activation count for {name}")
    rounded = np.floor(counts_by_expert.astype(np.float64) + 0.5).astype(np.float32)
    weights = np.ones_like(values)
    present = rounded > 0
    weights[present] = values[present] / rounded[present, None]
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError(f"Nonfinite imatrix data for {name}")
    return weights


def quantizer(path):
    library = ctypes.CDLL(path)
    encode = library.ggml_quantize_chunk
    encode.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    encode.restype = ctypes.c_size_t
    return encode


def encode_rows(encode, pool, threads, kind, width, rows, values, weights, payload):
    row_bytes = payload.size // rows
    step = (rows + threads - 1) // threads

    def run(first, last):
        expected = row_bytes * (last - first)
        size = encode(int(kind), values.ctypes.data + 4 * width * first,
                      payload.ctypes.data + row_bytes * first, 0, last - first, width,
                      weights.ctypes.data if weights is not None else None)
        if size != expected:
            raise ValueError("Native encoder returned an unexpected payload size")

    for result in pool.map(lambda first: run(first, min(first + step, rows)), range(0, rows, step)):
        pass


def main(request):
    source_path = request["Source"]
    matrix_path = request["Matrix"]
    initial = stamp(source_path), stamp(matrix_path), stamp(request["Library"])
    source = gguf.GGUFReader(source_path)
    matrix = gguf.GGUFReader(matrix_path)
    architecture = request.get("Architecture", "lfm3")
    if (architecture not in ("lfm3", "qwen4exp")
            or source.byte_order != "I" or matrix.byte_order != "I"
            or source.fields["general.architecture"].contents() != architecture
            or any(key.startswith("split.") for key in source.fields)
            or any(key.startswith("split.") for key in matrix.fields)):
        raise ValueError("Unsplit little-endian source and imatrix of the requested architecture are required")
    tensors = {tensor.name: tensor for tensor in source.tensors}
    matrix_tensors = {tensor.name: tensor for tensor in matrix.tensors}
    jobs = []
    timings = []
    trace = request.get("Timing")
    names = set()
    writer = gguf.GGUFWriter(request["Output"], architecture)
    try:
        for entry in request["Tensors"]:
            name = entry["Name"]
            tensor = tensors[name]
            kind = gguf.GGMLQuantizationType[entry["Type"]]
            shape = tuple(map(int, tensor.shape))
            if architecture == "lfm3":
                supported = len(shape) == 2
            else:
                supported = kind.name in ("Q8_0", "Q6_K") and (len(shape) == 2 or (len(shape) == 3 and shape[2] == 256
                             and name.split(".")[0] == "blk"
                             and len(name.split(".")) == 4
                             and name.split(".")[1].isdigit()
                             and name.split(".")[2:] in (
                                 ["ffn_gate_exps", "weight"], ["ffn_up_exps", "weight"],
                                 ["ffn_down_exps", "weight"])))
            if not supported or name in names or tensor.tensor_type != gguf.GGMLQuantizationType.BF16:
                raise ValueError(f"Invalid BF16 encoding request for {name}")
            names.add(name)
            width, rows = shape[:2]
            experts = shape[2] if len(shape) == 3 else 1
            byte_shape = gguf.quant_shape_to_byte_shape(shape[::-1], kind)
            writer.add_tensor_info(name, byte_shape, np.dtype(np.uint8), int(np.prod(byte_shape)), kind)
            jobs.append((entry, tensor, kind, width, rows, experts, byte_shape))
        # GGUF directory records include the tensor name plus fixed-width
        # shape/type/offset fields. Round each payload to writer alignment.
        alignment = writer.data_alignment
        payload_bytes = sum(((int(np.prod(shape)) + alignment - 1) // alignment) * alignment
                            for *_, shape in jobs)
        directory_budget = 128 + alignment + sum(len(name.encode("utf-8")) + 48 for name in names)
        if shutil.disk_usage(os.path.dirname(request["Output"])).free < payload_bytes + directory_budget:
            raise OSError("Insufficient space for calibrated tensor pack")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        encode = quantizer(request["Library"])
        threads = request["Threads"]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for entry, tensor, kind, width, rows, experts, byte_shape in jobs:
                start = time.monotonic_ns() if trace else 0
                if hashlib.sha256(memoryview(tensor.data)).hexdigest() != entry["SourceSha256"]:
                    raise ValueError(f"Source payload changed for {tensor.name}")
                verified = time.monotonic_ns() if trace else 0
                weights = weights_for(matrix_tensors, tensor.name, width, experts)
                normalized = time.monotonic_ns() if trace else 0
                payload = np.empty(byte_shape, dtype=np.uint8)
                expert_payload = payload.reshape(experts, rows, -1)
                source_rows = tensor.data.reshape(experts, rows, -1)
                # Bound the FP32 expansion of the two large revised Qwen4
                # matrices. They are row-independent and byte-qualified
                # against the native Q8_0 carrier in bounded batches.
                rows_per_batch = 512 if architecture == "qwen4exp" and tensor.name in (
                    "token_embd.weight", "output.weight") and experts == 1 else rows
                decode_ns = 0
                for index, source_expert in enumerate(source_rows):
                    for first in range(0, rows, rows_per_batch):
                        last = min(first + rows_per_batch, rows)
                        decode_start = time.monotonic_ns() if trace else 0
                        values = np.ascontiguousarray(gguf.dequantize(source_expert[first:last], tensor.tensor_type))
                        if trace:
                            decode_ns += time.monotonic_ns() - decode_start
                        encode_rows(encode, pool, threads, kind, width, last - first, values,
                                    weights[index] if weights is not None else None, expert_payload[index, first:last])
                encoded = time.monotonic_ns() if trace else 0
                writer.write_tensor_data(payload)
                if trace:
                    timings.append({
                        "tensor": tensor.name, "type": kind.name, "sourceBytes": tensor.n_bytes,
                        "encodedBytes": payload.nbytes, "verifyNs": verified - start,
                        "decodeNs": decode_ns, "imatrixNs": normalized - verified,
                        "encodeNs": encoded - normalized - decode_ns, "writeNs": time.monotonic_ns() - encoded,
                    })
    finally:
        writer.close()
    if initial != (stamp(source_path), stamp(matrix_path), stamp(request["Library"])):
        raise ValueError("An encoding input changed during the batch")
    sync_start = time.monotonic_ns() if trace else 0
    with open(request["Output"], "rb") as pack:
        os.fsync(pack.fileno())
    if trace:
        fsync_ns = time.monotonic_ns() - sync_start
        try:
            with open(trace, "w", encoding="utf-8") as stream:
                json.dump({"tensors": timings, "fsyncNs": fsync_ns}, stream)
        except OSError:
            pass


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as stream:
        main(json.load(stream))
