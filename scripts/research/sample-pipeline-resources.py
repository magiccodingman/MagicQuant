#!/usr/bin/env python3
"""Sample the Linux process tree and GPU sysfs counters without workload control."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def read_int(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def proc_stat(pid):
    data = (Path("/proc") / str(pid) / "stat").read_text()
    return data[data.rfind(")") + 2:].split()


def process_row(pid, name):
    directory = Path("/proc") / str(pid)
    try:
        fields = proc_stat(pid)
        row = {"pid": pid, "name": name, "start_ticks": int(fields[19]),
               "minor_faults": int(fields[7]), "major_faults": int(fields[9]),
               "cpu_ticks": int(fields[11]) + int(fields[12]), "rss_pages": int(fields[21])}
    except (OSError, IndexError, ValueError):
        return None

    try:
        counters = dict(line.split(": ", 1) for line in (directory / "io").read_text().splitlines())
        row["storage_read_bytes"] = int(counters["read_bytes"])
        row["storage_write_bytes"] = int(counters["write_bytes"])
    except (OSError, KeyError, ValueError):
        pass
    return row


def process_tree(root_pid):
    rows = subprocess.check_output(["ps", "-eo", "pid=,ppid=,comm="], text=True)
    names = {}
    children = {}
    for row in rows.splitlines():
        pid, parent, name = row.split(maxsplit=2)
        names[int(pid)] = name
        children.setdefault(int(parent), []).append(int(pid))
    pending = [root_pid]
    tree = []
    while pending:
        pid = pending.pop()
        pending.extend(children.get(pid, ()))
        if pid in names and (row := process_row(pid, names[pid])) is not None:
            tree.append(row)
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("gpu_sysfs", type=Path)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")

    identity = proc_stat(args.pid)[19]
    while True:
        try:
            if proc_stat(args.pid)[19] != identity:
                break
        except OSError:
            break
        print(json.dumps({
            "monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns(),
            "processes": process_tree(args.pid),
            "device_busy_percent": read_int(args.gpu_sysfs / "gpu_busy_percent"),
            "device_vram_used_bytes": read_int(args.gpu_sysfs / "mem_info_vram_used"),
        }), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
