"""Stage a byte-identical, paced copy for storage-isolated runtime research."""
import argparse
import hashlib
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
    def __init__(self, threshold, pressure_path=Path("/proc/pressure/io")):
        self.threshold = threshold
        self.pressure_path = pressure_path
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
                print(f"Staging paused at workstation I/O pressure {average:.2f}%", flush=True)
                paused = True
            time.sleep(1)
        if paused:
            print(f"Staging resumed at workstation I/O pressure {average:.2f}%", flush=True)
        self.next_check = time.monotonic() + 0.25


def stage(source, destination, expected, rate_mib, pacer=None):
    before = stamp(source)
    if before[2] == 0 or destination.exists():
        raise ValueError("Source must be nonempty and destination must be new")
    digest = hashlib.sha256()
    copied = 0
    alignment = 4096
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".source-copy-") as output:
        with mmap.mmap(-1, MIB) as buffer:
            direct = os.open(output.name, os.O_WRONLY | os.O_DIRECT)
            try:
                with subprocess.Popen(
                    ["dd", f"if={source}", "iflag=direct", "bs=1M", "status=none"], stdout=subprocess.PIPE
                ) as reader:
                    try:
                        while True:
                            if pacer is not None:
                                pacer.wait()
                            started = time.monotonic()
                            chunk = reader.stdout.read(MIB)
                            if not chunk:
                                break
                            digest.update(chunk)
                            length = len(chunk)
                            padded = (length + alignment - 1) // alignment * alignment
                            buffer[:length] = chunk
                            buffer[length:padded] = bytes(padded - length)
                            with memoryview(buffer)[:padded] as block:
                                if os.write(direct, block) != padded:
                                    raise OSError("Short direct destination write")
                            copied += length
                            time.sleep(max(0, padded / (rate_mib * MIB) - (time.monotonic() - started)))
                            if copied % (4 * 1024 * MIB) == 0:
                                print(f"Staged {copied // MIB} MiB", flush=True)
                    except BaseException:
                        reader.kill()
                        raise
                    if reader.wait() != 0:
                        raise OSError("Direct source read failed")
                if copied != before[2] or stamp(source) != before or digest.hexdigest() != expected:
                    raise ValueError("Source changed or failed the expected SHA-256 check")
                os.ftruncate(direct, copied)
                os.fsync(direct)
            finally:
                os.close(direct)
        # Link publishes only a complete file and fails if a destination appeared concurrently.
        os.link(output.name, destination)
    return copied


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--rate-mib", type=int, required=True)
    parser.add_argument("--soft-io-pressure", type=float)
    args = parser.parse_args()
    if args.rate_mib <= 0 or len(args.sha256) != 64 or any(c not in "0123456789abcdef" for c in args.sha256):
        parser.error("provide a positive rate and a lowercase SHA-256")
    threshold = args.soft_io_pressure
    if threshold is not None and (not math.isfinite(threshold) or not 0 < threshold <= 100):
        parser.error("soft I/O pressure must be a finite percentage above zero")
    pacer = IoPressurePacer(threshold) if threshold is not None else None
    print(f"Staged {stage(args.source, args.destination, args.sha256, args.rate_mib, pacer)} verified bytes.")
