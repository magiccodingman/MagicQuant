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


def process_row(pid, name, collect_pss=False):
    directory = Path("/proc") / str(pid)
    try:
        fields = proc_stat(pid)
        row = {"pid": pid, "name": name, "start_ticks": int(fields[19]),
               "minor_faults": int(fields[7]), "major_faults": int(fields[9]),
               "cpu_ticks": int(fields[11]) + int(fields[12]), "rss_pages": int(fields[21]),
               "threads": int(fields[17]), "state": fields[0], "last_cpu": int(fields[36])}
    except (OSError, IndexError, ValueError):
        return None

    try:
        counters = dict(line.split(": ", 1) for line in (directory / "io").read_text().splitlines())
        row["storage_read_bytes"] = int(counters["read_bytes"])
        row["storage_write_bytes"] = int(counters["write_bytes"])
        row["logical_read_bytes"] = int(counters["rchar"])
        row["logical_write_bytes"] = int(counters["wchar"])
    except (OSError, KeyError, ValueError):
        pass
    if collect_pss:
        row.update(named_counters(directory / "smaps_rollup",
                                  {"Pss", "Pss_Anon", "Pss_File", "SwapPss", "Locked"}, "kib"))
    return row


def named_counters(path, names, unit=None):
    result = {}
    try:
        for line in path.read_text().splitlines():
            name, value, *_ = line.replace(":", " ").split()
            if name in names:
                key = f"{name}_{unit}" if unit else name
                result[key] = int(value)
    except (OSError, ValueError):
        pass
    return result


def disk_counters(names):
    columns = ("reads_completed", "reads_merged", "sectors_read", "read_ms",
               "writes_completed", "writes_merged", "sectors_written", "write_ms",
               "in_flight", "active_ms", "weighted_ms")
    return {fields[2]: dict(zip(columns, map(int, fields[3:])))
            for line in Path("/proc/diskstats").read_text().splitlines()
            if (fields := line.split())[2] in names}


def pressure():
    return {name: {mode: int(values[-1].split("=")[1]) for mode, *values
                   in (line.split() for line in (Path("/proc/pressure") / name).read_text().splitlines())}
            for name in ("cpu", "memory", "io")}


def process_tree(root_pid, collect_pss=False):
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
        if pid in names and (row := process_row(pid, names[pid], collect_pss)) is not None:
            tree.append(row)
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("gpu_sysfs", type=Path)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--disk", action="append", default=[], help="Physical block device name to sample.")
    parser.add_argument("--pss-every", type=int, default=0, help="Collect PSS every N samples. Zero disables it.")
    args = parser.parse_args()
    if args.interval <= 0 or args.pss_every < 0:
        parser.error("--interval must be positive and --pss-every must be nonnegative")

    identity = proc_stat(args.pid)[19]
    index = 0
    while True:
        try:
            if proc_stat(args.pid)[19] != identity:
                break
        except OSError:
            break
        print(json.dumps({
            "monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns(),
            "processes": process_tree(args.pid, bool(args.pss_every and index % args.pss_every == 0)),
            "pressure_total_us": pressure(),
            "disk": disk_counters(args.disk) if args.disk else {},
            "host_memory_kib": named_counters(Path("/proc/meminfo"),
                {"MemAvailable", "Cached", "Dirty", "Writeback", "SwapFree", "AnonPages"}, None),
            "host_pages": named_counters(Path("/proc/vmstat"),
                {"pswpin", "pswpout", "pgmajfault", "workingset_refault_file", "pgscan_direct"}),
            "device_busy_percent": read_int(args.gpu_sysfs / "gpu_busy_percent"),
            "device_vram_used_bytes": read_int(args.gpu_sysfs / "mem_info_vram_used"),
        }), flush=True)
        index += 1
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
