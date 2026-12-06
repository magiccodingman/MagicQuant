"""Record the existing Qwen4 startup stability check before invoking the watchdog."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
import sys
import time

GPU = "0000:03:00.0"


def startup_failures(current, previous):
    failures = []
    if current["available_ram_mib"] < 48 * 1024:
        failures.append("host_ram")
    if current["memory_full_avg10"] >= 1:
        failures.append("memory_pressure")
    if current["io_full_avg10"] >= 2:
        failures.append("io_pressure")
    if current["swapout_pages"] > previous["swapout_pages"]:
        failures.append("swap_growth")
    if current["free_vram_mib"].get(GPU, 0) < 18 * 1024:
        failures.append("gpu0_vram")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission-log", required=True, type=Path)
    parser.add_argument("--observe-seconds", type=int, default=12)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("watchdog")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    cli = parser.parse_args()
    if not 12 <= cli.observe_seconds <= 120:
        parser.error("observation must be between 12 and 120 seconds")
    watchdog = runpy.run_path(cli.watchdog)
    snapshot = watchdog["snapshot"]
    previous = snapshot(["/mnt/world7", "/"])
    stable = 0
    with cli.admission_log.open("x") as out:
        for _ in range(cli.observe_seconds // 3):
            time.sleep(3)
            current = snapshot(["/mnt/world7", "/"])
            failures = startup_failures(current, previous)
            previous = current
            stable = 0 if failures else stable + 1
            out.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), failures=failures,
                                      consecutive_stable_samples=stable, **current)) + "\n")
            out.flush()
            if stable == 4:
                break
    if stable != 4:
        print("Qwen4 admission refused before evaluator launch", flush=True)
        return 75
    if cli.check_only:
        print("Qwen4 startup stability check passed without launching a workload", flush=True)
        return 0

    original_danger = watchdog["danger"]

    def tighter_pressure_stop(values, floor):
        return original_danger(values, floor) or (
            "retry pressure stop" if values["memory_full_avg10"] >= 2 or values["io_full_avg10"] >= 5 else None
        )

    execute = watchdog["main"]
    execute.__globals__["danger"] = tighter_pressure_stop
    sys.argv = [cli.watchdog, *cli.arguments]
    return execute()


if __name__ == "__main__":
    sys.exit(main())
