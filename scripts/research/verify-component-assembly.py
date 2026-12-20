"""Verify the retained assembly against tensor receipts in one paced direct read."""
import argparse
import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import runpy
import sys
import time

import gguf

BLOCK = 1024 * 1024
TABLE = "per_layer_token_embd.weight"
CHECKPOINT_BYTES = 64 * BLOCK


class ResumableSha256:
    """Use the public OpenSSL SHA256_CTX layout for private, same-runtime checkpoints."""

    class Context(ctypes.Structure):
        _fields_ = [("h", ctypes.c_uint32 * 8), ("low", ctypes.c_uint32), ("high", ctypes.c_uint32),
                    ("data", ctypes.c_uint32 * 16), ("pending", ctypes.c_uint), ("digest_size", ctypes.c_uint)]

    def __init__(self, library, saved=None, expected_bytes=0):
        self.library = library
        self.context = self.Context()
        if saved is None:
            if expected_bytes:
                raise ValueError("Missing SHA-256 checkpoint state")
            self.check(library.SHA256_Init(ctypes.byref(self.context)))
            return
        self.context = self.Context.from_buffer_copy(bytes.fromhex(saved))
        bit_count = (self.context.high << 32) | self.context.low
        if (bit_count != expected_bytes * 8 or self.context.pending != expected_bytes % 64
                or self.context.digest_size != 32):
            raise ValueError("Invalid SHA-256 checkpoint state")

    @staticmethod
    def check(result):
        if result != 1:
            raise OSError("OpenSSL SHA-256 operation failed")

    def update(self, data):
        block = (ctypes.c_char * len(data)).from_buffer(data)
        self.check(self.library.SHA256_Update(ctypes.byref(self.context), block, len(data)))

    def hexdigest(self):
        context = self.Context.from_buffer_copy(bytes(self.context))
        result = ctypes.create_string_buffer(32)
        self.check(self.library.SHA256_Final(result, ctypes.byref(context)))
        return result.raw.hex()

    def save(self):
        return bytes(self.context).hex()


def checkpoint_library():
    name = ctypes.util.find_library("crypto")
    if name != "libcrypto.so.3":
        raise OSError("Resumable verification requires Linux OpenSSL 3 libcrypto")
    library = ctypes.CDLL(name)
    library.SHA256_Init.argtypes = [ctypes.POINTER(ResumableSha256.Context)]
    library.SHA256_Update.argtypes = [ctypes.POINTER(ResumableSha256.Context), ctypes.c_void_p, ctypes.c_size_t]
    library.SHA256_Final.argtypes = [ctypes.c_void_p, ctypes.POINTER(ResumableSha256.Context)]
    library.OpenSSL_version.argtypes = [ctypes.c_int]
    library.OpenSSL_version.restype = ctypes.c_char_p
    return library


def checkpoint_state(path, identity):
    library = checkpoint_library()
    identity = [identity, library.OpenSSL_version(0).decode("ascii"), sys.byteorder, 1]
    assembly = runpy.run_path(str(Path(__file__).with_name("checkpoint-component-assembly.py")))
    save = assembly["save"]
    state = json.loads(path.read_text()) if path.exists() else {"identity": identity, "offset": 0}
    if state["identity"] != identity:
        raise ValueError("Verification checkpoint identity changed")
    return library, state, lambda value: save(path, {"identity": identity, **value})


def checkpoint_plan(path, identity, sources, receipt, original_stamps):
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["identity"] != identity:
            raise ValueError("Verification range plan identity changed")
        return cached["plan"]
    plan = stage_plan(*sources, receipt)
    if [stamp(source) for source in sources] != original_stamps:
        raise OSError("Assembly or source changed while preparing the range plan")
    save = runpy.run_path(str(Path(__file__).with_name("checkpoint-component-assembly.py")))["save"]
    save(path, {"identity": identity, "plan": plan})
    return plan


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


def stage_plan(candidate, trunk, native, receipt):
    if not receipt["complete"] or receipt["offset"] != candidate.stat().st_size:
        raise ValueError("Resumable assembly is incomplete")
    sources = [native, trunk]
    for path, expected in zip(sources, receipt["identity"]["inputs"], strict=True):
        if [str(path.resolve()), *stamp(path)] != expected:
            raise ValueError("Resumable assembly input identity differs")
    if list(stamp(candidate)[:2]) != receipt["staged_file"]:
        raise ValueError("Resumable assembly file identity differs")
    emitted = inventory(candidate)
    header_end = min(int(t.data_offset) for t in emitted.values())
    with candidate.open("rb") as f:
        if hashlib.sha256(f.read(header_end)).hexdigest() != receipt["identity"]["header"]:
            raise ValueError("Resumable assembly header digest differs")
    reference = inventory(trunk)
    if TABLE in reference:
        raise ValueError("The separated trunk already contains Engram")
    reference[TABLE] = inventory(native)[TABLE]
    if emitted.keys() != reference.keys():
        raise ValueError("Resumable assembly tensor inventory differs")
    chunks = iter(receipt["chunks"])
    extents = []
    for tensor in sorted(emitted.values(), key=lambda t: t.data_offset):
        expected = reference[tensor.name]
        if (tensor.tensor_type != expected.tensor_type or tuple(tensor.shape) != tuple(expected.shape)
                or tensor.n_bytes != expected.n_bytes):
            raise ValueError(f"Type, shape or byte count mismatch for {tensor.name}")
        offset, end = int(tensor.data_offset), int(tensor.data_offset + tensor.n_bytes)
        while offset < end:
            chunk = next(chunks, None)
            if chunk is None or chunk[0] != offset or not 0 < chunk[1] <= end - offset:
                raise ValueError(f"Incomplete checkpoint coverage of {tensor.name}")
            extents.append((offset, offset + chunk[1], tensor.name, chunk[2]))
            offset += chunk[1]
    if next(chunks, None) is not None:
        raise ValueError("Checkpoint contains extra byte ranges")
    table = emitted[TABLE]
    return extents, (int(table.data_offset), int(table.data_offset + table.n_bytes),
                     receipt["identity"]["authoritative_table_sha256"]), len(emitted)


def scan(candidate, size, extents, rate, table_extent=None, wait_for_io=None, checkpoint=None):
    full = hashlib.sha256()
    tensor = hashlib.sha256()
    table = hashlib.sha256()
    index = 0
    start = 0
    new_range_hash = hashlib.sha256
    if checkpoint is not None:
        library, state, save = checkpoint
        start = state["offset"]
        if not 0 <= start < size or start % CHECKPOINT_BYTES:
            raise ValueError("Invalid verification checkpoint offset")
        if start:
            index = next((i for i, extent in enumerate(extents) if extent[1] > start), len(extents))
        extent_bytes = max(0, start - extents[index][0]) if index < len(extents) else 0
        table_bytes = max(0, min(start, table_extent[1]) - table_extent[0])
        full = ResumableSha256(library, state.get("full"), start)
        tensor = ResumableSha256(library, state.get("tensor"), extent_bytes)
        table = ResumableSha256(library, state.get("table"), table_bytes)
        new_range_hash = lambda: ResumableSha256(library)
    fd = os.open(candidate, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, BLOCK) as buffer, memoryview(buffer) as block:
            for offset in range(start, size, BLOCK):
                if wait_for_io is not None:
                    wait_for_io()
                started = time.monotonic()
                count = os.preadv(fd, [block], offset)
                if count != min(BLOCK, size - offset):
                    raise OSError("Incomplete direct artifact read")
                full.update(block[:count])
                limit = offset + count
                if table_extent is not None:
                    begin, end, _ = table_extent
                    if begin < limit and end > offset:
                        table.update(block[max(0, begin - offset):min(count, end - offset)])
                while index < len(extents) and extents[index][0] < limit:
                    begin, end, name, expected = extents[index]
                    tensor.update(block[max(0, begin - offset):min(count, end - offset)])
                    if end > limit:
                        break
                    if tensor.hexdigest() != expected:
                        raise ValueError(f"Emitted payload digest mismatch for {name}")
                    tensor = new_range_hash()
                    index += 1
                if checkpoint is not None and limit < size and limit % CHECKPOINT_BYTES == 0:
                    save({"offset": limit, "full": full.save(), "tensor": tensor.save(), "table": table.save()})
                time.sleep(max(0, count / rate - (time.monotonic() - started)))
    finally:
        os.close(fd)
    if index != len(extents):
        raise ValueError("Artifact ended before each tensor could be verified")
    if table_extent is not None and table.hexdigest() != table_extent[2]:
        raise ValueError("Emitted Engram digest differs from the pinned authoritative digest")
    return full.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("candidate", "trunk", "native", "receipt"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--mib-per-second", type=int, default=64)
    parser.add_argument("--pause-at-io-pressure", type=float, metavar="PERCENT",
                        help="pause reads at this Linux full I/O pressure before the external watchdog stops the run")
    parser.add_argument("--checkpointed", action="store_true", help="verify a completed resumable assembly journal")
    parser.add_argument("--verification-checkpoint", type=Path, help="retain a private resumable hash checkpoint")
    args = parser.parse_args()
    if args.mib_per_second < 1:
        parser.error("The read pace must be positive")
    wait_for_io = None
    if args.pause_at_io_pressure is not None:
        if not 0 < args.pause_at_io_pressure <= 100:
            parser.error("The I/O pressure threshold must be between 0 and 100")
        pacer = runpy.run_path(str(Path(__file__).with_name("stage-authoritative-source.py")))["IoPressurePacer"]
        wait_for_io = pacer(args.pause_at_io_pressure, activity="Verification").wait
    sources = [args.candidate, args.trunk, args.native]
    stamps = [stamp(path) for path in sources]
    size = stamps[0][2]
    receipt_bytes = args.receipt.read_bytes()
    receipt = json.loads(receipt_bytes)
    if args.verification_checkpoint is None:
        if args.checkpointed:
            extents, table_extent, tensor_count = stage_plan(*sources, receipt)
        else:
            extents = extent_plan(*sources, receipt)
            table_extent, tensor_count = None, len(extents)
        validate_extents(extents, size)
        digest = scan(args.candidate, size, extents, args.mib_per_second * 1024**2, table_extent, wait_for_io)
    else:
        if not args.checkpointed:
            parser.error("Verification checkpoints require a completed assembly journal")
        path = args.verification_checkpoint
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            identity = [[str(p.resolve()), list(s)] for p, s in zip(sources, stamps, strict=True)]
            identity.append(hashlib.sha256(receipt_bytes).hexdigest())
            plan_path = path.with_suffix(path.suffix + ".plan")
            extents, table_extent, tensor_count = checkpoint_plan(plan_path, identity, sources, receipt, stamps)
            validate_extents(extents, size)
            checkpoint = checkpoint_state(path, identity)
            digest = scan(args.candidate, size, extents, args.mib_per_second * 1024**2, table_extent, wait_for_io, checkpoint)
    if [stamp(path) for path in sources] != stamps:
        raise OSError("Assembly or source identity changed during verification")
    print(json.dumps({"file_sha256": digest, "file_bytes": size, "tensor_count": tensor_count,
                      "tensor_bytes": sum(end - start for start, end, _, _ in extents),
                      "authoritative_table_sha256": table_extent[2] if table_extent else receipt["authoritative_table_sha256"]}, indent=2))


def validate_extents(extents, size):
    previous = 0
    for begin, end, name, _ in extents:
        if not previous <= begin < end <= size:
            raise ValueError(f"Invalid physical extent for {name}")
        previous = end


if __name__ == "__main__":
    main()
