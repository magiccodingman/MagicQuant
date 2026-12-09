#!/usr/bin/env python3
"""Reconcile monotonic pipeline span work and wall time."""
import argparse
from collections import Counter, defaultdict
import json
import math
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
    for span in spans.values():
        duration = span["end"] - span["start"]
        child_union = union_length((child["start"], child["end"]) for child in children[span["id"]])
        grouped[span["name"]].append((span, duration / frequency, (duration - child_union) / frequency))
        if span["name"] == "candidate.evaluate":
            route_counts[(span["outcome"] or {}).get("route", "unrecorded")] += 1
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
    return {
        "status": status["status"],
        "observed_wall_seconds": (root["end"] - root["start"]) / frequency,
        "root_unattributed_seconds": grouped[root["name"]][0][2],
        "candidate_routes": dict(route_counts),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--chrome-trace", type=Path, help="Write a Chrome/Perfetto timeline JSON file.")
    args = parser.parse_args()
    summary = summarize(args.trace)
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
        args.chrome_trace.write_text(json.dumps({"traceEvents": events}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
