#!/usr/bin/env python3
"""Reconcile monotonic pipeline span work and wall time."""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path


def union_length(intervals):
    total = 0
    end = None
    for start, finish in sorted(intervals):
        total += max(0, finish - (start if end is None else max(start, end)))
        end = finish if end is None else max(end, finish)
    return total


def subtract_children(span, child_spans):
    cursor = span["start"]
    for child in sorted(child_spans, key=lambda item: item["start"]):
        if child["start"] > cursor:
            yield cursor, child["start"]
        cursor = max(cursor, child["end"])
    if cursor < span["end"]:
        yield cursor, span["end"]


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(fraction * len(ordered)) - 1]


def summarize(path):
    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    if len({item["run"] for item in records}) != 1:
        raise ValueError("Expected one trace session.")
    values = [item["value"] for item in records]
    header, = [item for item in values if item["eventType"] == "run"]
    status, = [item for item in values if item["eventType"] == "status"]
    if header["schema"] != 1 or header["frequency"] <= 0:
        raise ValueError("Unsupported trace schema or clock frequency.")
    frequency = header["frequency"]
    spans = {}
    children = defaultdict(list)
    for item in values:
        if item["eventType"] != "span":
            continue
        key = item["id"]
        if key in spans or item["end"] < item["start"]:
            raise ValueError("Duplicate span or invalid bounds.")
        spans[key] = item
        children[item["parent"]].append(item)
    root, = children[None]
    for key, child_spans in children.items():
        if key is None:
            continue
        parent = spans.get(key)
        if parent is None or any(
            child["id"] <= key or child["start"] < parent["start"] or child["end"] > parent["end"]
            for child in child_spans
        ):
            raise ValueError("A child span is inconsistent with its parent.")
    grouped = defaultdict(list)
    route_counts = Counter()
    native_by_executable = defaultdict(list)
    candidate_batches = []
    outcome_counts = defaultdict(Counter)
    for span in spans.values():
        duration = span["end"] - span["start"]
        child_union = union_length((child["start"], child["end"]) for child in children[span["id"]])
        grouped[span["name"]].append((span, duration / frequency, (duration - child_union) / frequency))
        if span["name"] == "candidate.evaluate":
            route_counts[(span["outcome"] or {}).get("route", "unrecorded")] += 1
        outcome = span["outcome"] or {}
        if span["name"] == "native.process":
            native_by_executable[outcome.get("executable") or "unrecorded"].append(duration / frequency)
        if span["name"] == "candidate.batch" and outcome:
            candidate_batches.append(outcome)
        for field in ("cacheHit", "route", "reason"):
            if field in outcome and isinstance(outcome[field], (str, bool)):
                outcome_counts[span["name"]][f"{field}={outcome[field]}"] += 1
    stages = {}
    for name, rows in grouped.items():
        durations = [row[1] for row in rows]
        wall = union_length((row[0]["start"], row[0]["end"]) for row in rows) / frequency
        exclusive_wall = union_length(
            interval for span, _, _ in rows for interval in subtract_children(span, children[span["id"]])
        ) / frequency
        stages[name] = {
            "count": len(rows), "exclusive_wall_union_seconds": exclusive_wall, "inclusive_work_seconds": sum(durations),
            "exclusive_work_seconds": sum(row[2] for row in rows),
            "wall_union_seconds": wall, "overlapping_work_seconds": sum(durations) - wall,
            "p50_seconds": percentile(durations, .50), "p95_seconds": percentile(durations, .95),
            "max_seconds": max(durations),
        }
    selection_workers = defaultdict(list)
    scorer_by_route = defaultdict(list)
    for child in spans.values():
        if child["name"] != "native.process":
            continue
        parent = spans.get(child["parent"])
        while parent is not None and parent["name"] != "candidate.evaluate":
            parent = spans.get(parent["parent"])
        if parent is not None:
            executable = (child["outcome"] or {}).get("executable")
            interval = child["start"], child["end"]
            selection_workers[executable].append(interval)
            if executable == "llama-perplexity":
                route = (parent["outcome"] or {}).get("route", "unrecorded")
                scorer_by_route[route].append(interval)
    quant_intervals = selection_workers["llama-quantize"]
    score_intervals = selection_workers["llama-perplexity"]
    quant_wall = union_length(quant_intervals)
    score_wall = union_length(score_intervals)
    shared_wall = quant_wall + score_wall - union_length(quant_intervals + score_intervals)
    return {
        "status": status["status"],
        "observed_wall_seconds": (root["end"] - root["start"]) / frequency,
        "root_unattributed_seconds": grouped[root["name"]][0][2],
        "candidate_routes": dict(route_counts),
        "candidate_native_overlap": {
            "ordinary_quantizer_wall_seconds": quant_wall / frequency,
            "candidate_scorer_wall_seconds": score_wall / frequency,
            "scorer_wall_seconds_by_candidate_outcome": {
                route: union_length(intervals) / frequency for route, intervals in scorer_by_route.items()
            },
            "intersection_wall_seconds": shared_wall / frequency,
            "seconds_to_first_candidate_score_start":
                (min(start for start, _ in score_intervals) - root["start"]) / frequency if score_intervals else None,
            "scope": "Native quantizer and perplexity process intervals under candidate evaluation. Candidate outcome attributes the attempt and may include fallback processes.",
        },
        "candidate_batches": candidate_batches,
        "scheduler_events": [
            {"seconds": (item["tick"] - root["start"]) / frequency,
             "parent": item["parent"], "correlation": item["correlation"], **item["outcome"]}
            for item in sorted(values, key=lambda event: event.get("tick", 0))
            if item["eventType"] == "point" and item["name"] == "gpu.scheduler"
        ],
        "stage_outcome_counts": dict(outcome_counts),
        "native_by_executable": {
            name: {"count": len(durations), "work_seconds": sum(durations),
                   "p50_seconds": percentile(durations, .50), "p95_seconds": percentile(durations, .95),
                   "max_seconds": max(durations)}
            for name, durations in native_by_executable.items()
        },
        "stages": stages,
        "timeline": [
            {"id": item["id"], "parent": item["parent"], "stage": item["name"],
             "correlation": item["correlation"],
             "start_seconds": (item["start"] - root["start"]) / frequency,
             "end_seconds": (item["end"] - root["start"]) / frequency,
             "outcome": item["outcome"]}
            for item in sorted(spans.values(), key=lambda item: (item["start"], item["id"]))
        ],
    }


def summarize_resources(path, clock_ticks, page_size):
    with path.open() as stream:
        samples = [json.loads(line) for line in stream]
    previous = {}
    deltas = Counter()
    peak_rss = 0
    peak_pss = None
    peak_threads = 0
    for sample in samples:
        processes = sample["processes"]
        peak_rss = max(peak_rss, sum(row["rss_pages"] for row in processes) * page_size)
        peak_threads = max(peak_threads, sum(row.get("threads", 0) for row in processes))
        if processes and all("Pss_kib" in row for row in processes):
            peak_pss = max(peak_pss or 0, sum(row["Pss_kib"] for row in processes) * 1024)
        for row in sample["processes"]:
            identity = row["pid"], row["start_ticks"]
            if identity in previous:
                for field in ("cpu_ticks", "storage_read_bytes", "storage_write_bytes", "logical_read_bytes",
                              "logical_write_bytes", "minor_faults", "major_faults"):
                    if field in row and field in previous[identity]:
                        deltas[field] += max(0, row[field] - previous[identity][field])
            previous[identity] = row
    busy = [s["device_busy_percent"] for s in samples if s["device_busy_percent"] is not None]
    vram = [s["device_vram_used_bytes"] for s in samples if s["device_vram_used_bytes"] is not None]
    def delta(first, last):
        return {key: last[key] - value for key, value in first.items()
                if key in last and last[key] >= value}

    disks = {}
    pressure = {}
    host_pages = {}
    if len(samples) >= 2:
        first, last = samples[0], samples[-1]
        span = (last["monotonic_ns"] - first["monotonic_ns"]) / 1e9
        for name, begin in first.get("disk", {}).items():
            if name not in last.get("disk", {}) or span <= 0:
                continue
            counters = delta(begin, last["disk"][name])
            counters.pop("in_flight", None)
            disks[name] = {"counters": counters,
                           "read_MiB_s": counters["sectors_read"] * 512 / 1048576 / span,
                           "write_MiB_s": counters["sectors_written"] * 512 / 1048576 / span}
        for name, modes in first.get("pressure_total_us", {}).items():
            pressure[name] = delta(modes, last.get("pressure_total_us", {}).get(name, {}))
        host_pages = delta(first.get("host_pages", {}), last.get("host_pages", {}))
    return {
        "sample_count": len(samples),
        "sampled_process_count": len(previous),
        "sampled_cpu_seconds_lower_bound": deltas.pop("cpu_ticks", 0) / clock_ticks,
        "sampled_counter_deltas_lower_bound": dict(deltas),
        "peak_sampled_tree_rss_sum_bytes": peak_rss,
        "peak_sampled_tree_pss_bytes": peak_pss,
        "peak_sampled_tree_threads": peak_threads or None,
        "device_wide_disks": disks,
        "host_pressure_delta_us": pressure,
        "host_vm_counter_deltas": host_pages,
        "gpu_zero_busy_samples": busy.count(0),
        "gpu_busy_samples": len(busy),
        "gpu_busy_percent_sample_mean": sum(busy) / len(busy) if busy else None,
        "peak_sampled_device_vram_used_bytes": max(vram, default=None),
        "limitations": "Process deltas omit pre-first/post-last and unsampled lifetimes. RSS can double-count shared pages. GPU counters include all device users and sampling misses transients.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--chrome-trace", type=Path, help="Write a Chrome/Perfetto timeline JSON file.")
    parser.add_argument("--resources", type=Path, help="Summarize process and device samples collected on this host.")
    parser.add_argument("--clock-ticks", type=int, default=os.sysconf("SC_CLK_TCK"))
    parser.add_argument("--page-size", type=int, default=os.sysconf("SC_PAGE_SIZE"))
    args = parser.parse_args()
    summary = summarize(args.trace)
    if args.resources:
        if args.clock_ticks <= 0 or args.page_size <= 0:
            parser.error("--clock-ticks and --page-size must be positive")
        summary["resources"] = summarize_resources(args.resources, args.clock_ticks, args.page_size)
    if args.chrome_trace:
        lanes = {}
        events = []
        for row in summary["timeline"]:
            lane = row["correlation"] or "pipeline"
            if lane not in lanes:
                lanes[lane] = len(lanes) + 1
                events.append({"name": "thread_name", "ph": "M", "pid": 1,
                               "tid": lanes[lane], "args": {"name": lane}})
            events.append({
                "name": row["stage"], "ph": "X", "pid": 1, "tid": lanes[lane],
                "ts": row["start_seconds"] * 1e6,
                "dur": (row["end_seconds"] - row["start_seconds"]) * 1e6,
                "args": {"id": row["id"], "parent": row["parent"], "outcome": row["outcome"]},
            })
        if summary["scheduler_events"]:
            queue_lane = len(lanes) + 1
            events.append({"name": "thread_name", "ph": "M", "pid": 1,
                           "tid": queue_lane, "args": {"name": "GPU scheduler"}})
            for event in summary["scheduler_events"]:
                events.append({"name": "Scheduler state", "ph": "C", "pid": 1, "tid": queue_lane,
                               "ts": event["seconds"] * 1e6,
                               "args": {"Ready": event["readyDepth"], "Reserved": event["reservedDevices"]}})
        args.chrome_trace.write_text(json.dumps({"traceEvents": events}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
