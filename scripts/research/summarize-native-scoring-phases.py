#!/usr/bin/env python3
"""Match native scoring intervals to GPU traces on the same monotonic clock."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def merge(spans):
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def length(spans):
    return sum(end - start for start, end in merge(spans))


def intersection(one, other):
    left, right = merge(one), merge(other)
    i = j = total = 0
    while i < len(left) and j < len(right):
        start, end = left[i]
        lo, hi = right[j]
        total += max(0, min(end, hi) - max(start, lo))
        if end < hi:
            i += 1
        else:
            j += 1
    return total


def summarize(phases_path, profile):
    phases = defaultdict(list)
    with phases_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            phases[row["phase"]].append((int(row["start_ns"]), int(row["end_ns"])))
    if len(phases.get("scoring_window", [])) != 1:
        raise ValueError("Expected exactly one completed scoring window.")
    window = phases.pop("scoring_window")
    start, end = window[0]
    if end <= start:
        raise ValueError("Invalid scoring window.")
    gpu = defaultdict(list)
    for path in profile.rglob("*.csv"):
        if "kernel_trace" in path.name:
            kind = "kernel"
        elif "memory_copy_trace" in path.name:
            kind = "copy"
        else:
            continue
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                spans = gpu[row.get("Direction", kind)]
                spans.append((int(row["Start_Timestamp"]), int(row["End_Timestamp"])))
    if not intersection(gpu["kernel"], window):
        raise ValueError("GPU kernel timestamps do not intersect the scorer clock.")
    inference = [span for name in ("decode_call", "logits_access_copy", "explicit_sync") for span in phases[name]]
    return {
        "window_seconds": (end - start) / 1e9,
        "native_phase_seconds": {key: length(spans) / 1e9 for key, spans in phases.items()},
        "client_decode_logits_sync_union_seconds": length(inference) / 1e9,
        "client_decode_logits_sync_fraction": intersection(inference, window) / (end - start),
        "device": {
            key: {
                "events_intersecting_score": sum(a < end and b > start for a, b in spans),
                "scoring_window_union_seconds": intersection(spans, window) / 1e9,
                "client_decode_logits_sync_overlap_seconds": intersection(spans, inference) / 1e9,
            }
            for key, spans in gpu.items()
        },
        "limitations": (
            "Client spans include host dispatch, waits and logits access. They do not measure "
            "exclusive useful CPU work or production Brrr Duty Cycle. Device copies lack byte counts "
            "in these ROCm CSVs. A scoring-window overlap is an observation, not a critical-path estimate."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.phases, args.profile), indent=2))
