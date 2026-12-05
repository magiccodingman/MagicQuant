"""Optional cgroup-v2 observations for the guarded Qwen4 workstation runtime."""
from pathlib import Path


def read_scope_telemetry():
    try:
        scope = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::/"))
        path = Path("/sys/fs/cgroup") / scope.lstrip("/")
        events = dict(line.split() for line in (path / "memory.events").read_text().splitlines())
        pressure = next(line for line in (path / "memory.pressure").read_text().splitlines()
                        if line.startswith("full "))
        return {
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
