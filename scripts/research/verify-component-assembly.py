"""Verify the retained assembly against tensor receipts in one paced direct read."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

import gguf

BLOCK = 1024 * 1024
TABLE = "per_layer_token_embd.weight"


def stamp(path):
    info = os.stat(path)
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def inventory(path):
    return {tensor.name: tensor for tensor in gguf.GGUFReader(path).tensors}


def extent_plan(candidate, trunk, native, receipt):
    reference = inventory(trunk)
    if TABLE in reference:
        raise ValueError("The separated trunk already contains Engram")
    reference[TABLE] = inventory(native)[TABLE]
    emitted = inventory(candidate)
    payloads = receipt["payloads"]
    if emitted.keys() != reference.keys() or emitted.keys() != payloads.keys():
        raise ValueError("Tensor inventory differs")
    for name, tensor in emitted.items():
        expected = reference[name]
        recorded = payloads[name]
        if (tensor.tensor_type != expected.tensor_type or tuple(tensor.shape) != tuple(expected.shape)
                or tensor.n_bytes != expected.n_bytes or recorded["bytes"] != tensor.n_bytes
                or recorded["offset"] != tensor.data_offset or tensor.n_bytes <= 0):
            raise ValueError(f"Type, shape or byte extent mismatch for {name}")
    if payloads[TABLE]["sha256"] != receipt["authoritative_table_sha256"]:
        raise ValueError("Engram receipt does not match the authoritative digest")
    return sorted((int(t.data_offset), int(t.data_offset + t.n_bytes), name, payloads[name]["sha256"])
                  for name, t in emitted.items())


def scan(candidate, size, extents, rate):
    full = hashlib.sha256()
    tensor = hashlib.sha256()
    index = 0
    fd = os.open(candidate, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, BLOCK) as buffer, memoryview(buffer) as block:
            for offset in range(0, size, BLOCK):
                started = time.monotonic()
                count = os.preadv(fd, [block], offset)
                if count != min(BLOCK, size - offset):
                    raise OSError("Incomplete direct artifact read")
                full.update(block[:count])
                limit = offset + count
                while index < len(extents) and extents[index][0] < limit:
                    begin, end, name, expected = extents[index]
                    tensor.update(block[max(0, begin - offset):min(count, end - offset)])
                    if end > limit:
                        break
                    if tensor.hexdigest() != expected:
                        raise ValueError(f"Emitted payload digest mismatch for {name}")
                    tensor = hashlib.sha256()
                    index += 1
                time.sleep(max(0, count / rate - (time.monotonic() - started)))
    finally:
        os.close(fd)
    if index != len(extents):
        raise ValueError("Artifact ended before each tensor could be verified")
    return full.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("candidate", "trunk", "native", "receipt"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--mib-per-second", type=int, default=64)
    args = parser.parse_args()
    if args.mib_per_second < 1:
        parser.error("The read pace must be positive")
    sources = [args.candidate, args.trunk, args.native]
    stamps = [stamp(path) for path in sources]
    size = stamps[0][2]
    receipt = json.loads(args.receipt.read_text())
    extents = extent_plan(*sources, receipt)
    previous = 0
    for begin, end, name, _ in extents:
        if begin < previous or end > size:
            raise ValueError(f"Invalid physical extent for {name}")
        previous = end
    digest = scan(args.candidate, size, extents, args.mib_per_second * 1024**2)
    if [stamp(path) for path in sources] != stamps:
        raise OSError("Assembly or source identity changed during verification")
    print(json.dumps({"file_sha256": digest, "file_bytes": size, "tensor_count": len(extents),
                      "tensor_bytes": sum(end - start for start, end, _, _ in extents),
                      "authoritative_table_sha256": receipt["authoritative_table_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
