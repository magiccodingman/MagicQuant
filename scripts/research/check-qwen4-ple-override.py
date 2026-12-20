"""Validate Qwen4 Engram sidecar registration without allocating model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import gguf
import numpy as np

TABLE = "per_layer_token_embd.weight"


def check(runtime: Path, native: Path, scratch: Path) -> dict:
    reader = gguf.GGUFReader(native)
    table = next(tensor for tensor in reader.tensors if tensor.name == TABLE)
    width, rows = map(int, table.shape)
    if table.tensor_type != gguf.GGMLQuantizationType.BF16 or width % 32:
        raise ValueError("Expected a BF16 table with Q8-compatible row width")
    sidecar_bytes = rows * (width // 32) * 34
    bin_dir = runtime / "build/bin"
    source = Path(__file__).with_name("probe-qwen4-ple-loader.cpp")
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        directory = Path(temporary)
        executable = directory / "probe"
        subprocess.run(["g++", "-O0", "-I" + str(runtime / "include"), "-I" + str(runtime / "ggml/include"),
                        str(source), "-L" + str(bin_dir), "-Wl,-rpath," + str(bin_dir), "-lllama",
                        "-o", str(executable)], check=True)
        stub = directory / "METADATA-ONLY-NOT-FOR-INFERENCE.gguf"
        writer = gguf.GGUFWriter(stub, arch="qwen4exp")
        writer.add_tensor_info(TABLE, (rows, width // 32 * 34), np.dtype("uint8"),
                               sidecar_bytes, gguf.GGMLQuantizationType.Q8_0)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        out = writer.fout[0]
        writer.write_padding(out, out.tell())
        out.flush()
        out.truncate(out.tell() + sidecar_bytes)
        writer.close()
        allocated = stub.stat().st_blocks * 512
        if allocated > 1024 * 1024:
            raise ValueError("Metadata-only fixture exceeded its physical allocation budget")

        def probe(model_paths):
            result = subprocess.run(
                ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=2G",
                 "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%", "timeout", "30", "nice", "-n", "12",
                 str(executable), *map(str, model_paths)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            if result.returncode or not re.search(r"no_alloc\s*=\s*1", result.stdout):
                raise RuntimeError(result.stdout[-5000:])
            counts = dict(re.findall(r"metadata_only_model_(bytes|parameters)=(\d+)", result.stdout))
            if set(counts) != {"bytes", "parameters"}:
                raise ValueError("Loader probe did not return expected metadata")
            return {key: int(value) for key, value in counts.items()}, result.stdout

        baseline, _ = probe([native])
        replacement, log = probe([native, stub])
        if (f"tensor '{TABLE}' overridden by" not in log or
                baseline["parameters"] != replacement["parameters"] or
                baseline["bytes"] - replacement["bytes"] != int(table.n_bytes) - sidecar_bytes):
            raise ValueError("Loader did not register the expected replacement table")
        with (bin_dir / "libllama.so").open("rb") as library:
            library_digest = hashlib.file_digest(library, "sha256").hexdigest()
        return {
            "scope": "CPU metadata-only loader; no allocated weight payload or scoring",
            "libllama_sha256": library_digest, "baseline": baseline, "replacement": replacement,
            "table": TABLE, "shape": [width, rows], "replacement_type": "Q8_0",
            "table_payload_delta_bytes": baseline["bytes"] - replacement["bytes"],
            "temporary_sparse_fixture_allocated_bytes": allocated,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.runtime.resolve(), args.native.resolve(), args.scratch.resolve()), indent=2))
