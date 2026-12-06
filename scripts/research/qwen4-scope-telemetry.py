"""Optional cgroup-v2 observations for the guarded Qwen4 workstation runtime."""
from pathlib import Path


def read_member_storage_counters(path, proc_root=Path("/proc")):
    try:
        members = (path / "cgroup.procs").read_text().split()
    except OSError:
        return {}

    result = {}
    for pid in members:
        if not pid.isdecimal():
            continue
        try:
            process = proc_root / pid
            start = (process / "stat").read_text().rsplit(")", 1)[1].split()[19]
            io = dict(line.split(":", 1) for line in (process / "io").read_text().splitlines())
            # Verify the PID still refers to the same process after reading I/O.
            if (process / "stat").read_text().rsplit(")", 1)[1].split()[19] == start:
                result[f"{pid}:{start}"] = {key: int(io[key]) for key in ("read_bytes", "write_bytes")}
        except (OSError, ValueError, KeyError, IndexError):
            continue
    return result


def read_scope_io(path):
    try:
        pressure = next(line for line in (path / "io.pressure").read_text().splitlines()
                        if line.startswith("full "))
        result = {"io_full_avg10": float(pressure.split()[1].split("=")[1])}
    except (OSError, StopIteration, ValueError, IndexError):
        result = {}

    try:
        devices = {}
        for line in (path / "io.stat").read_text().splitlines():
            if not line.strip():
                continue
            device, *metrics = line.split()
            devices[device] = {key: int(value) for key, value in
                               (metric.split("=", 1) for metric in metrics)}
        result["io_by_device"] = devices
    except (OSError, ValueError):
        pass
    if "io_by_device" not in result:
        result["io_by_live_process"] = read_member_storage_counters(path)
    return result


def read_scope_telemetry():
    try:
        scope = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::/"))
        path = Path("/sys/fs/cgroup") / scope.lstrip("/")
        events = dict(line.split() for line in (path / "memory.events").read_text().splitlines())
        pressure = next(line for line in (path / "memory.pressure").read_text().splitlines()
                        if line.startswith("full "))
        return {
            **read_scope_io(path),
            "memory_current_bytes": int((path / "memory.current").read_text()),
            "swap_current_bytes": int((path / "memory.swap.current").read_text()),
            "memory_full_avg10": float(pressure.split()[1].split("=")[1]),
            "memory_events": {key: int(events[key]) for key in ("high", "max", "oom", "oom_kill")},
        }
    except (OSError, StopIteration, ValueError, KeyError, IndexError):
        return None


if __name__ == "__main__":
    import json

    print(json.dumps(read_scope_telemetry(), indent=2))
