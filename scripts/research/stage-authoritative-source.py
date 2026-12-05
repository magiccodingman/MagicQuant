"""Stage a byte-identical, paced copy for storage-isolated runtime research."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time

MIB = 1024 * 1024


def stamp(path):
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


def stage(source, destination, expected, rate_mib):
    before = stamp(source)
    if before[2] == 0 or destination.exists():
        raise ValueError("Source must be nonempty and destination must be new")
    digest = hashlib.sha256()
    copied = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".source-copy-") as output:
        with subprocess.Popen(
            ["dd", f"if={source}", "iflag=direct", "bs=1M", "status=none"], stdout=subprocess.PIPE
        ) as reader:
            try:
                started = time.monotonic()
                while chunk := reader.stdout.read(MIB):
                    digest.update(chunk)
                    output.write(chunk)
                    copied += len(chunk)
                    elapsed = time.monotonic() - started
                    time.sleep(max(0, copied / (rate_mib * MIB) - elapsed))
                    if copied % (4 * 1024 * MIB) == 0:
                        print(f"Staged {copied // MIB} MiB", flush=True)
            except BaseException:
                reader.kill()
                raise
            if reader.wait() != 0:
                raise OSError("Direct source read failed")
        if copied != before[2] or stamp(source) != before or digest.hexdigest() != expected:
            raise ValueError("Source changed or failed the expected SHA-256 check")
        output.flush()
        os.fsync(output.fileno())
        # Link publishes only a complete file and fails if a destination appeared concurrently.
        os.link(output.name, destination)
    return copied


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--rate-mib", type=int, required=True)
    args = parser.parse_args()
    if args.rate_mib <= 0 or len(args.sha256) != 64 or any(c not in "0123456789abcdef" for c in args.sha256):
        parser.error("provide a positive rate and a lowercase SHA-256")
    print(f"Staged {stage(args.source, args.destination, args.sha256, args.rate_mib)} verified bytes.")
