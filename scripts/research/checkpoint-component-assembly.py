"""Stage a restartable, exact BF16 assembly for independent verification."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
import time

import gguf

ROOT = Path(__file__).parent
ASSEMBLER = runpy.run_path(str(ROOT / "stream-component-panel.py"))
TABLE = ASSEMBLER["TABLE"]
BLOCK = ASSEMBLER["BLOCK"]


def identity(path):
    info = path.stat()
    return [str(path.resolve()), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def save(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
            temporary.replace(path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def validate_inputs(args):
    native = gguf.GGUFReader(args.native)
    trunk = gguf.GGUFReader(args.trunk)
    table = next(t for t in native.tensors if t.name == TABLE)
    if (native.endianess != gguf.GGUFEndian.LITTLE or trunk.endianess != native.endianess
            or native.fields["general.architecture"].contents() != trunk.fields["general.architecture"].contents()
            or any(t.name == TABLE for t in trunk.tensors)
            or table.tensor_type != gguf.GGMLQuantizationType.BF16
            or any(key.startswith("general.tensor_extra.") for key in (*trunk.fields, *native.fields))):
        raise ValueError("Incompatible source or separated trunk for exact assembly")
    return trunk, table


def assemble(args):
    trunk, table = validate_inputs(args)
    tensors = [*trunk.tensors, table]
    path = args.workspace / "unverified.gguf"
    journal = args.workspace / "assembly.json"
    inputs = [identity(args.native), identity(args.trunk)]
    with tempfile.NamedTemporaryFile(dir=args.workspace) as header:
        writer = ASSEMBLER["prepare_writer"](Path(header.name), trunk, table, table.tensor_type, tensors, False)
        writer.write_padding(writer.fout[0], writer.fout[0].tell())
        writer.close()
        header_bytes = Path(header.name).read_bytes()
        alignment = writer.data_alignment
    fields = {"inputs": inputs, "header": hashlib.sha256(header_bytes).hexdigest(),
              "authoritative_table_sha256": args.expected_engram_sha256}
    position = len(header_bytes)
    extents = {}
    for tensor in tensors:
        size = int(tensor.n_bytes)
        extents[tensor.name] = (position, size)
        position += (size + alignment - 1) // alignment * alignment
    if journal.exists():
        state = json.loads(journal.read_text())
        if state["identity"] != fields or identity(path)[1:3] != state["staged_file"]:
            raise ValueError("Assembly checkpoint identity changed")
    else:
        with path.open("xb") as out:
            out.write(header_bytes)
            out.flush()
            os.fdatasync(out.fileno())
        state = {"identity": fields, "staged_file": identity(path)[1:3], "offset": len(header_bytes),
                 "chunks": [], "complete": False}
        save(journal, state)
    offset = state["offset"]
    if not len(header_bytes) <= offset <= min(position, path.stat().st_size):
        raise ValueError("Assembly checkpoint offset is outside the staged file")
    if state["complete"]:
        if offset != position or path.stat().st_size != position:
            raise ValueError("Complete assembly has an unexpected length")
        print(f"Staged assembly already complete at {offset} bytes", flush=True)
        return
    pacer = runpy.run_path(str(ROOT / "stage-authoritative-source.py"))["IoPressurePacer"](
        args.pause_at_io_pressure)
    with path.open("r+b") as out, args.native.open("rb", buffering=0) as native, args.trunk.open("rb", buffering=0) as carrier:
        if out.read(len(header_bytes)) != header_bytes:
            raise ValueError("Staged header differs from the reconstructed layout")
        out.truncate(offset)
        out.seek(offset)
        pending = 0
        dropped = offset // ASSEMBLER["PAGE"] * ASSEMBLER["PAGE"]

        def checkpoint():
            nonlocal pending, dropped
            if [identity(args.native), identity(args.trunk)] != inputs:
                raise ValueError("Assembly input changed during staging")
            dropped = ASSEMBLER["flush_output"](out, dropped)
            state["offset"] = out.tell()
            save(journal, state)
            pending = 0

        for tensor in tensors:
            start, size = extents[tensor.name]
            end = start + size
            padded_end = (end + alignment - 1) // alignment * alignment
            if out.tell() >= padded_end:
                continue
            source = native if tensor.name == TABLE else carrier
            while out.tell() < end:
                pacer.wait()
                started = time.monotonic()
                at = out.tell()
                count = min(BLOCK, end - at)
                source_offset = int(tensor.data_offset) + at - start
                data = os.pread(source.fileno(), count, source_offset)
                if len(data) != count:
                    raise OSError("Short source tensor read")
                out.write(data)
                os.posix_fadvise(source.fileno(), source_offset, count, os.POSIX_FADV_DONTNEED)
                state["chunks"].append([at, count, hashlib.sha256(data).hexdigest()])
                pending += count
                if pending >= 8 * BLOCK:
                    checkpoint()
                time.sleep(max(0, count / (args.mib_per_second * 1024**2) - (time.monotonic() - started)))
            out.write(bytes(padded_end - out.tell()))
            print(f"Staged {tensor.name} through byte {out.tell()}", flush=True)
        state["complete"] = True
        checkpoint()
    print(f"Staged {position} bytes. Independent verification is pending.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "trunk", "workspace"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-engram-sha256", required=True)
    parser.add_argument("--mib-per-second", type=int, default=32)
    parser.add_argument("--pause-at-io-pressure", type=float, default=2)
    args = parser.parse_args()
    if (len(args.expected_engram_sha256) != 64 or
            any(c not in "0123456789abcdef" for c in args.expected_engram_sha256)):
        parser.error("Expected Engram digest must be a lowercase SHA-256")
    if args.mib_per_second <= 0 or not 0 < args.pause_at_io_pressure <= 100:
        parser.error("Invalid staging pace or pressure threshold")
    args.workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.workspace / "assembly.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assemble(args)


if __name__ == "__main__":
    main()
