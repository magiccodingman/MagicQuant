"""Stage a byte-identical, paced copy for storage-isolated runtime research."""
import argparse
import fcntl
import hashlib
import json
import mmap
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

MIB = 1024 * 1024


def stamp(path):
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


class IoPressurePacer:
    def __init__(self, threshold, pressure_path=Path("/proc/pressure/io"), activity="Staging"):
        self.threshold = threshold
        self.pressure_path = pressure_path
        self.activity = activity
        self.next_check = 0.0

    def wait(self):
        if time.monotonic() < self.next_check:
            return
        paused = False
        while True:
            full = next(line for line in self.pressure_path.read_text().splitlines() if line.startswith("full "))
            average = float(dict(item.split("=", 1) for item in full.split()[1:])["avg10"])
            if average < self.threshold:
                break
            if not paused:
                print(f"{self.activity} paused at workstation I/O pressure {average:.2f}%", flush=True)
                paused = True
            time.sleep(1)
        if paused:
            print(f"{self.activity} resumed at workstation I/O pressure {average:.2f}%", flush=True)
        self.next_check = time.monotonic() + 0.25


def paced_read(path, offset, rate_mib, pacer, consume):
    with subprocess.Popen(
        ["dd", f"if={path}", "iflag=direct", "bs=1M", f"skip={offset // MIB}", "status=none"],
        stdout=subprocess.PIPE,
    ) as reader:
        try:
            while True:
                if pacer is not None:
                    pacer.wait()
                started = time.monotonic()
                chunk = reader.stdout.read(MIB)
                if not chunk:
                    break
                consume(chunk)
                time.sleep(max(0, len(chunk) / (rate_mib * MIB) - (time.monotonic() - started)))
        except BaseException:
            reader.kill()
            raise
        if reader.wait() != 0:
            raise OSError("Direct read failed")


def copy_direct(source, partial, offset, size, rate_mib, pacer, digest=None):
    copied = offset
    with mmap.mmap(-1, MIB) as buffer:
        direct = os.open(partial, os.O_WRONLY | os.O_DIRECT | os.O_NOFOLLOW)
        try:
            os.ftruncate(direct, offset)
            os.lseek(direct, offset, os.SEEK_SET)

            def write(chunk):
                nonlocal copied
                if digest is not None:
                    digest.update(chunk)
                length = len(chunk)
                alignment = 4096
                padded = (length + alignment - 1) // alignment * alignment
                buffer[:length] = chunk
                buffer[length:padded] = bytes(padded - length)
                with memoryview(buffer)[:padded] as block:
                    if os.write(direct, block) != padded:
                        raise OSError("Short direct destination write")
                copied += length
                if copied % (4 * 1024 * MIB) == 0:
                    print(f"Staged {copied // MIB} MiB", flush=True)

            paced_read(source, offset, rate_mib, pacer, write)
            if copied != size:
                raise ValueError("Unexpected direct copy byte count")
            os.ftruncate(direct, copied)
            os.fsync(direct)
        finally:
            os.close(direct)


def stage(source, destination, expected, rate_mib, pacer=None):
    before = stamp(source)
    if before[2] == 0 or destination.exists():
        raise ValueError("Source must be nonempty and destination must be new")
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".source-copy-") as output:
        copy_direct(source, output.name, 0, before[2], rate_mib, pacer, digest)
        if stamp(source) != before or digest.hexdigest() != expected:
            raise ValueError("Source changed or failed the expected SHA-256 check")
        os.link(output.name, destination)
    return before[2]


def linux_stamp(path):
    return subprocess.check_output(
        ["stat", "--dereference", "--format=%d:%i:%s:%y:%z", "--", path], text=True).removesuffix("\n")


def verify_matched_ranges(source, partial, directory, expected, rate_mib, pacer, source_receipt):
    authority = json.loads(source_receipt.read_text())
    if (authority.get("SchemaVersion") != 1 or authority.get("FullPath") != str(source.resolve()) or
            authority.get("Sha256") != expected or authority.get("FileStamp") != linux_stamp(source)):
        raise ValueError("Source digest receipt does not match the current authoritative file")

    identity = {"source": list(stamp(source)), "partial": list(stamp(partial)), "sha256": expected}
    total = identity["source"][2]
    if total != identity["partial"][2]:
        raise ValueError("Range verification requires a complete staged copy")
    progress = directory / "verified-ranges.json"
    offset = 0
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved.get("identity") != identity:
            raise ValueError("A range verification input changed")
        offset = saved["verified_prefix_bytes"]
        if not isinstance(offset, int) or not 0 <= offset <= total or (offset != total and offset % (64 * MIB)):
            raise ValueError("Invalid verified prefix length")
    print(f"Verifying matching source and destination ranges from {offset // MIB} MiB", flush=True)
    source_fd = os.open(source, os.O_RDONLY | os.O_DIRECT)
    try:
        partial_fd = os.open(partial, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
        try:
            with mmap.mmap(-1, MIB) as source_bytes, mmap.mmap(-1, MIB) as staged_bytes:
                while offset < total:
                    if pacer is not None:
                        pacer.wait()
                    started = time.monotonic()
                    size = min(MIB, total - offset)
                    if (os.preadv(source_fd, [source_bytes], offset) != size or
                            os.preadv(partial_fd, [staged_bytes], offset) != size):
                        raise OSError(f"Short direct read at byte {offset}")
                    with memoryview(source_bytes)[:size] as a, memoryview(staged_bytes)[:size] as b:
                        if a != b:
                            raise ValueError(f"Staged bytes differ from the authoritative source at range {offset}")
                    offset += size
                    if offset % (64 * MIB) == 0 or offset == total:
                        if list(stamp(source)) != identity["source"] or list(stamp(partial)) != identity["partial"]:
                            raise ValueError("A range verification input changed")
                        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as file:
                            temporary = Path(file.name)
                            json.dump({"identity": identity, "verified_prefix_bytes": offset}, file)
                            file.flush()
                            os.fsync(file.fileno())
                        temporary.replace(progress)
                    time.sleep(max(0, 2 * size / (rate_mib * MIB) - (time.monotonic() - started)))
        finally:
            os.close(partial_fd)
    finally:
        os.close(source_fd)
    if (list(stamp(source)) != identity["source"] or list(stamp(partial)) != identity["partial"] or
            authority["FileStamp"] != linux_stamp(source)):
        raise ValueError("A verified input changed before publication")


def stage_resumable(source, destination, expected, rate_mib, pacer=None, source_receipt=None):
    before = stamp(source)
    if before[2] == 0 or destination.exists():
        raise ValueError("Source must be nonempty and destination must be new")
    directory = destination.parent / f".{destination.name}.staging"
    directory.mkdir(mode=0o700, exist_ok=True)
    partial = directory / "unverified.part"
    receipt = directory / "source.json"
    identity = {"source": str(source.resolve()), "stamp": list(before), "sha256": expected}
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists():
            if json.loads(receipt.read_text()) != identity:
                raise ValueError("Checkpoint belongs to a different source identity")
        else:
            if partial.exists():
                raise ValueError("Checkpoint payload lacks its source identity")
            with receipt.open("x") as out:
                json.dump(identity, out)
                out.flush()
                os.fsync(out.fileno())
        if not partial.exists():
            partial.touch(mode=0o600, exist_ok=False)
        size = partial.stat().st_size
        if size > (before[2] + 4095) // 4096 * 4096:
            raise ValueError("Checkpoint exceeds source size")
        if size != before[2]:
            if source_receipt is not None:
                raise ValueError("Range verification requires a complete staged copy")
            offset = min(size, before[2] - 1) // MIB * MIB
            print(f"Resuming direct copy from {offset // MIB} MiB", flush=True)
            copy_direct(source, partial, offset, before[2], rate_mib, pacer)

        if source_receipt is not None:
            verify_matched_ranges(source, partial, directory, expected, rate_mib, pacer, source_receipt)
        else:
            saved = stamp(partial)
            digest = hashlib.sha256()
            print("Verifying complete staged bytes before publication", flush=True)
            paced_read(partial, 0, rate_mib, pacer, digest.update)
            if stamp(partial) != saved or stamp(source) != before or digest.hexdigest() != expected:
                raise ValueError("Staged bytes failed verification or the source changed")
        os.link(partial, destination)
        partial.unlink()
    return before[2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--rate-mib", type=int, required=True)
    parser.add_argument("--soft-io-pressure", type=float)
    parser.add_argument("--resumable", action="store_true")
    parser.add_argument("--verified-source-receipt", type=Path)
    args = parser.parse_args()
    if args.rate_mib <= 0 or len(args.sha256) != 64 or any(c not in "0123456789abcdef" for c in args.sha256):
        parser.error("provide a positive rate and a lowercase SHA-256")
    threshold = args.soft_io_pressure
    if threshold is not None and (not math.isfinite(threshold) or not 0 < threshold <= 100):
        parser.error("soft I/O pressure must be a finite percentage above zero")
    pacer = IoPressurePacer(threshold) if threshold is not None else None
    if args.verified_source_receipt is not None and not args.resumable:
        parser.error("range verification requires --resumable")
    if args.resumable:
        size = stage_resumable(args.source, args.destination, args.sha256, args.rate_mib, pacer, args.verified_source_receipt)
    else:
        size = stage(args.source, args.destination, args.sha256, args.rate_mib, pacer)
    print(f"Staged {size} verified bytes.")
