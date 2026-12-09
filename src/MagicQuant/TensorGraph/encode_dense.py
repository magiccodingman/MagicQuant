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


def weights_for(matrix, name, width):
    sums = matrix.get(name + ".in_sum2")
    counts = matrix.get(name + ".counts")
    if sums is None and counts is None:
        return None
    if (sums is None or counts is None or sums.n_elements != width or counts.n_elements != 1
            or sums.tensor_type != gguf.GGMLQuantizationType.F32
            or counts.tensor_type != gguf.GGMLQuantizationType.F32):
        raise ValueError(f"Unsupported dense imatrix layout for {name}")
    values = sums.data.reshape(-1)
    count = float(counts.data.reshape(-1)[0])
    if not np.isfinite(count) or count < 0 or count >= 2**63:
        raise ValueError(f"Invalid activation count for {name}")
    count = np.float32(np.floor(count + 0.5))
    weights = np.ascontiguousarray(values / count if count > 0 else np.ones_like(values))
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError(f"Nonfinite dense imatrix data for {name}")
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
    if (source.byte_order != "I" or matrix.byte_order != "I"
            or source.fields["general.architecture"].contents() != "lfm3"
            or any(key.startswith("split.") for key in source.fields)
            or any(key.startswith("split.") for key in matrix.fields)):
        raise ValueError("Unsplit little-endian LFM3 source and imatrix are required")
    tensors = {tensor.name: tensor for tensor in source.tensors}
    matrix_tensors = {tensor.name: tensor for tensor in matrix.tensors}
    jobs = []
    timings = []
    trace = request.get("Timing")
    names = set()
    writer = gguf.GGUFWriter(request["Output"], "lfm3")
    try:
        for entry in request["Tensors"]:
            name = entry["Name"]
            tensor = tensors[name]
            kind = gguf.GGMLQuantizationType[entry["Type"]]
            if name in names or tensor.tensor_type != gguf.GGMLQuantizationType.BF16 or len(tensor.shape) != 2:
                raise ValueError(f"Invalid BF16 encoding request for {name}")
            names.add(name)
            width, rows = map(int, tensor.shape)
            byte_shape = gguf.quant_shape_to_byte_shape((rows, width), kind)
            writer.add_tensor_info(name, byte_shape, np.dtype(np.uint8), int(np.prod(byte_shape)), kind)
            jobs.append((entry, tensor, kind, width, rows, byte_shape))
        # GGUF directory records include the tensor name plus fixed-width
        # shape/type/offset fields. Round each payload to writer alignment.
        alignment = writer.data_alignment
        payload_bytes = sum(((int(np.prod(shape)) + alignment - 1) // alignment) * alignment
                            for _, _, _, _, _, shape in jobs)
        directory_budget = 128 + alignment + sum(len(name.encode("utf-8")) + 48 for name in names)
        if shutil.disk_usage(os.path.dirname(request["Output"])).free < payload_bytes + directory_budget:
            raise OSError("Insufficient space for calibrated tensor pack")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        encode = quantizer(request["Library"])
        threads = request["Threads"]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for entry, tensor, kind, width, rows, byte_shape in jobs:
                start = time.monotonic_ns() if trace else 0
                if hashlib.sha256(memoryview(tensor.data)).hexdigest() != entry["SourceSha256"]:
                    raise ValueError(f"Source payload changed for {tensor.name}")
                verified = time.monotonic_ns() if trace else 0
                values = np.ascontiguousarray(gguf.dequantize(tensor.data, tensor.tensor_type))
                decoded = time.monotonic_ns() if trace else 0
                weights = weights_for(matrix_tensors, tensor.name, width)
                normalized = time.monotonic_ns() if trace else 0
                payload = np.empty(byte_shape, dtype=np.uint8)
                encode_rows(encode, pool, threads, kind, width, rows, values, weights, payload)
                encoded = time.monotonic_ns() if trace else 0
                writer.write_tensor_data(payload)
                if trace:
                    timings.append({
                        "tensor": tensor.name, "type": kind.name, "sourceBytes": tensor.n_bytes,
                        "encodedBytes": payload.nbytes, "verifyNs": verified - start,
                        "decodeNs": decoded - verified, "imatrixNs": normalized - decoded,
                        "encodeNs": encoded - normalized, "writeNs": time.monotonic_ns() - encoded,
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
