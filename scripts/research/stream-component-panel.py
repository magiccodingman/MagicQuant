"""Build matched Engram research fixtures with bounded positional reads and writeback."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import runpy
import time

import gguf
import numpy as np

TABLE = "per_layer_token_embd.weight"
BLOCK = 8 * 1024 * 1024
PAGE = os.sysconf("SC_PAGESIZE")


def flush_output(out, previous_end):
    out.flush()
    os.fdatasync(out.fileno())
    end = out.tell() // PAGE * PAGE
    if end > previous_end:
        os.posix_fadvise(out.fileno(), previous_end, end - previous_end, os.POSIX_FADV_DONTNEED)
    return end


def prepare_writer(output, trunk, table, scheme, tensors, component_only):
    arch = trunk.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(output, arch=arch, endianess=trunk.endianess)
    for key, field in trunk.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        if component_only and key != "general.alignment":
            continue
        value = field.contents()
        if key == "general.alignment":
            writer.add_custom_alignment(value)
        elif value is not None:
            kind = field.types[0]
            writer.add_key_value(key, value, kind, field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
    for tensor in tensors:
        if tensor.name != TABLE:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, int(tensor.n_bytes), tensor.tensor_type)
        elif scheme == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor_info(TABLE, table.data.shape, table.data.dtype, int(table.n_bytes), scheme)
        else:
            width, rows = map(int, table.shape)
            writer.add_tensor_info(TABLE, (rows, width // 32 * 34), np.dtype("uint8"), rows * (width // 32 * 34), scheme)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    return writer


def configure_quantizer(library):
    lib = c.CDLL(str(library))
    for name in ("ggml_bf16_to_fp32_row", "quantize_row_q8_0_ref"):
        function = getattr(lib, name)
        function.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
        function.restype = None
    return lib


def build(args):
    native = gguf.GGUFReader(args.native)
    trunk = native if args.component_only else gguf.GGUFReader(args.trunk)
    if trunk.endianess != gguf.GGUFEndian.LITTLE or native.endianess != trunk.endianess:
        raise ValueError("This research harness supports little-endian inputs")
    if trunk.fields["general.architecture"].contents() != native.fields["general.architecture"].contents():
        raise ValueError("Source architectures differ")
    table = next(t for t in native.tensors if t.name == TABLE)
    trunk_table = next((t for t in trunk.tensors if t.name == TABLE), None)
    if (trunk_table is None) != args.separated_trunk:
        raise ValueError("Trunk Engram inventory does not match the requested assembly mode")
    if (table.tensor_type != gguf.GGMLQuantizationType.BF16 or
        (trunk_table is not None and not np.array_equal(table.shape, trunk_table.shape)) or
        len(table.shape) != 2 or table.shape[0] % 32):
        raise ValueError("Unsupported authoritative table layout")
    if any(key.startswith("general.tensor_extra.") for key in trunk.fields):
        raise ValueError("Component-specific metadata requires separate validation")

    scheme = gguf.GGMLQuantizationType[args.scheme]
    lib = configure_quantizer(args.library)
    tmp = args.output.with_suffix(".partial")
    with tmp.open("xb"):
        pass
    tensors = [table] if args.component_only else trunk.tensors
    if args.separated_trunk:
        tensors = [*tensors, table]
    writer = prepare_writer(tmp, trunk, table, scheme, tensors, args.component_only)
    out = writer.fout[0]
    source_hash = hashlib.sha256()
    receipts = {}
    pending_writeback = 0
    dropped_output_end = 0
    pacer = None
    if args.pause_at_io_pressure is not None:
        pacer_type = runpy.run_path(str(Path(__file__).with_name("stage-authoritative-source.py")))["IoPressurePacer"]
        pacer = pacer_type(args.pause_at_io_pressure)

    with open(args.native, "rb", buffering=0) as source, open(args.trunk or args.native, "rb", buffering=0) as original:
        for tensor in tensors:
            is_table = tensor.name == TABLE
            source_tensor, file = (table, source) if is_table else (tensor, original)
            converting = is_table and args.scheme == "Q8_0"
            offset = source_tensor.data_offset
            remaining = int(source_tensor.n_bytes)
            payload = hashlib.sha256()
            writer.write_padding(out, out.tell())
            dest_start = out.tell()
            while remaining:
                if pacer is not None:
                    pacer.wait()
                block_started = time.monotonic()
                take = min(remaining, BLOCK)
                data = os.pread(file.fileno(), take, offset)
                if len(data) != take:
                    raise OSError("Short tensor read")
                if is_table:
                    source_hash.update(data)
                if converting:
                    bf16 = np.frombuffer(data, dtype=np.uint16)
                    floats = np.empty(bf16.size, np.float32)
                    quantized = np.empty(bf16.size // 32 * 34, np.uint8)
                    lib.ggml_bf16_to_fp32_row(bf16.ctypes.data, floats.ctypes.data, bf16.size)
                    lib.quantize_row_q8_0_ref(floats.ctypes.data, quantized.ctypes.data, bf16.size)
                    data = memoryview(quantized)
                out.write(data)
                payload.update(data)
                os.posix_fadvise(file.fileno(), offset, take, os.POSIX_FADV_DONTNEED)
                offset += take
                remaining -= take
                pending_writeback += len(data)
                if pending_writeback >= 8 * BLOCK:
                    dropped_output_end = flush_output(out, dropped_output_end)
                    pending_writeback = 0
                if args.mib_per_second:
                    time.sleep(max(0, len(data) / (args.mib_per_second * 1024**2) - (time.monotonic() - block_started)))
            size = out.tell() - dest_start
            receipts[tensor.name] = {"offset": dest_start, "bytes": size, "sha256": payload.hexdigest()}
            writer.write_padding(out, size)
            print(f"{tensor.name} {size} bytes", flush=True)
    flush_output(out, dropped_output_end)
    writer.close()
    reader = gguf.GGUFReader(tmp)
    if [tensor.name for tensor in reader.tensors] != [tensor.name for tensor in tensors]:
        raise ValueError("Emitted GGUF has an unexpected tensor inventory")
    for tensor in reader.tensors:
        receipt = receipts[tensor.name]
        if tensor.data_offset != receipt["offset"] or tensor.n_bytes != receipt["bytes"]:
            raise ValueError(f"Emitted GGUF disagrees with recorded layout for {tensor.name}")
    if next(t for t in reader.tensors if t.name == TABLE).tensor_type != scheme:
        raise ValueError("Emitted table representation differs")
    source_digest = source_hash.hexdigest()
    if args.expected_native_table_sha256 and source_digest != args.expected_native_table_sha256:
        raise ValueError("Authoritative table bytes do not match the expected digest")
    os.link(tmp, args.output)
    tmp.unlink()
    args.output.with_suffix(".json").write_text(json.dumps({
        "scheme": args.scheme, "component_only": args.component_only, "authoritative_table_sha256": source_digest, "payloads": receipts,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trunk", type=Path)
    mode.add_argument("--component-only", action="store_true",
                      help="emit a single-table sidecar for the pinned llama.cpp --ple override")
    parser.add_argument("--separated-trunk", action="store_true", help="assemble a trunk that omits Engram")
    parser.add_argument("--expected-native-table-sha256")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scheme", choices=("BF16", "Q8_0"), required=True)
    parser.add_argument("--mib-per-second", type=int, default=48)
    parser.add_argument("--pause-at-io-pressure", type=float,
                        help="pause between slabs at this system full I/O pressure percentage")
    options = parser.parse_args()
    if options.separated_trunk and (options.trunk is None or not options.expected_native_table_sha256):
        parser.error("Separated assembly requires --trunk and the expected authoritative table SHA-256")
    if options.mib_per_second < 0:
        parser.error("--mib-per-second must be nonnegative")
    if options.pause_at_io_pressure is not None and not 0 < options.pause_at_io_pressure <= 100:
        parser.error("--pause-at-io-pressure must be above 0 and at most 100")
    build(options)
