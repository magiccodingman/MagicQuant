#!/usr/bin/env python3
"""Summarize host and owned process observations from the pipeline sampler."""

import argparse
import json
from pathlib import Path


def summarize(rows):
    first, last = rows[0], rows[-1]
    span = (last["monotonic_ns"] - first["monotonic_ns"]) / 1e9
    processes = {}
    for row in rows:
        for process in row["processes"]:
            key = (process["pid"], process["start_ticks"])
            record = processes.setdefault(key, {"pid": key[0], "start_ticks": key[1], "name": process["name"]})
            for field in ("Pss_kib", "Pss_Anon_kib", "Pss_File_kib", "SwapPss_kib", "Locked_kib",
                          "storage_read_bytes", "storage_write_bytes", "major_faults"):
                if field in process:
                    record[field] = max(record.get(field, 0), process[field])
    simultaneous_pss = [
        sum(process["Pss_kib"] for process in row["processes"])
        for row in rows
        if row["processes"] and all("Pss_kib" in process for process in row["processes"])
    ]
    return {
        "samples": len(rows),
        "sample_span_seconds": span,
        "min_mem_available_kib": min(row["host_memory_kib"]["MemAvailable"] for row in rows),
        "peak_sampled_complete_tree_pss_kib": max(simultaneous_pss, default=None),
        "peak_sampled_device_vram_bytes": max(row["device_vram_used_bytes"] for row in rows),
        "system_pressure_percent": {
            resource: {
                kind: (last["pressure_total_us"][resource][kind] - baseline) / (span * 1e4)
                if span else None
                for kind, baseline in counters.items()
            }
            for resource, counters in first["pressure_total_us"].items()
        },
        "system_page_counter_deltas": {
            key: last["host_pages"][key] - baseline for key, baseline in first["host_pages"].items()
        },
        "system_device_bytes": {
            device: {
                kind: 512 * (last["disk"][device][counter] - counters[counter])
                for kind, counter in (("read", "sectors_read"), ("written", "sectors_written"))
            }
            for device, counters in first["disk"].items()
        },
        "per_process_peak_samples_and_last_observed_counters": list(processes.values()),
        "limitations": (
            "System and device deltas include other workloads. Process I/O counters can omit work after the "
            "last sample and the kernel can include reaped child I/O in parent counters. Do not sum them. "
            "PSS peaks are observed snapshots only."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    lines = args.samples.read_text().splitlines()
    if not lines:
        parser.error("The sampler file has no observations.")
    print(json.dumps(summarize([json.loads(line) for line in lines]), indent=2))


if __name__ == "__main__":
    main()
