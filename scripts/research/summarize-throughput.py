#!/usr/bin/env python3
"""Compare evaluator and preparation availability over an ordinary pipeline trace."""
import argparse
from collections import Counter, defaultdict
from importlib.machinery import SourceFileLoader
import json
from pathlib import Path

profiling = SourceFileLoader("pipeline_profile", str(Path(__file__).with_name(
    "summarize-pipeline-trace.py"))).load_module()


def category(row):
    name = row["stage"]
    result = row.get("outcome") or {}
    if name == "native.process" and result.get("executable") == "llama-perplexity":
        return "native-evaluator-active"
    if name == "queue.gpu":
        return "evaluator-ready-wait"
    if name in ("queue.scratch", "queue.encoding-writer", "queue.encoding-contracts",
                "graph.standalone-export", "sqlite.inventory.register-encoding-batch"):
        return "scratch-publication"
    if name == "encoding.calibrated-batch" and result.get("misses", 0) > 0:
        return "missing-encodings"
    if name.startswith(("graph.prepare-", "graph.measure-layout", "graph.layout-template",
                        "benchmark.selected-evidence", "benchmark.selected-verify")):
        return "recipe-or-evidence-preparation"
    if name in ("reference.prepare", "hardware.plan"):
        return "reference-or-hardware-setup"
    if name in ("prediction.materialize", "selection.measure", "prediction.anomaly"):
        return "scientific-planning"
    if name in ("benchmark.selected-publish", "scratch.cleanup"):
        return "result-processing"
    if name == "candidate.evaluate":
        return "candidate-active-unattributed"
    return None


def measured_windows(summary, width):
    marks = defaultdict(Counter)
    marks[0]
    marks[summary["observed_wall_seconds"]]
    candidates = []
    parents = {row["id"]: row for row in summary["timeline"]}
    encodings = defaultdict(Counter)
    leases = {}
    for row in summary["timeline"]:
        a, b = row["start_seconds"], row["end_seconds"]
        result = row.get("outcome") or {}
        label = category(row)
        if label:
            marks[a][label] += 1
            marks[b][label] -= 1
        if row["stage"] in ("candidate.evaluate", "encoding.calibrated-batch"):
            parent = parents.get(row["parent"])
            while parent and parent["stage"] != "candidate.batch":
                parent = parents.get(parent["parent"])
            phase = (parent.get("outcome") or {}).get("phase") if parent else None
            phase = phase or "outside named candidate batch"
            index = int(b // width)
            if row["stage"] == "candidate.evaluate":
                if result.get("route") in ("ordinary", "selected-fresh"):
                    candidates.append((b, b - a, phase))
            else:
                for field in ("hits", "misses", "bytes"):
                    encodings[phase, index][field] += result.get(field, 0)
        if row["stage"] == "queue.scratch" and result.get("capacityBudgetBytes", 0) > 0:
            leases[result["leaseId"].replace("-", "")] = (b, result["reservationBytes"], result["rootIndex"])
    reserved = defaultdict(list)
    for row in summary["timeline"]:
        lease = (row["correlation"] or "").replace("-", "")
        if row["stage"] == "scratch.cleanup" and lease in leases:
            start, size, root_index = leases[lease]
            reserved[root_index].extend([(start, size), (row["end_seconds"], -size)])
    totals = {}
    for root, events in reserved.items():
        used = peak = 0
        for _, change in sorted(events):
            used += change
            peak = max(peak, used)
        totals[root] = peak

    priority = ("native-evaluator-active", "evaluator-ready-wait", "scratch-publication",
                "missing-encodings", "recipe-or-evidence-preparation", "reference-or-hardware-setup",
                "scientific-planning", "result-processing", "candidate-active-unattributed")
    exclusive = Counter()
    overlap = Counter()
    live = Counter()
    points = sorted(marks)
    for a, b in zip(points, points[1:]):
        live.update(marks[a])
        order = [name for name in priority if live[name] > 0]
        exclusive[order[0] if order else "unattributed-or-no-visible-work"] += b - a
        for secondary in order[1:]:
            overlap[secondary] += b - a
    fresh = defaultdict(list)
    for end, seconds, phase in candidates:
        fresh[phase, int(end // width)].append(seconds)
    windows = []
    for phase, i in sorted(fresh.keys() | encodings.keys(), key=lambda key: (key[1], key[0])):
        duration = min(width, summary["observed_wall_seconds"] - i * width)
        scored = fresh[phase, i]
        windows.append({"phase": phase, "since_start_seconds": i * width,
                        "fresh_candidate_results": len(scored),
                        "fresh_results_per_hour_of_window": len(scored) * 3600 / duration if duration > 0 else None,
                        "median_candidate_seconds": profiling.percentile(scored, .5) if scored else None,
                        "encoding_hits": encodings[phase, i]["hits"], "encoding_misses": encodings[phase, i]["misses"],
                        "serialized_pack_bytes": encodings[phase, i]["bytes"]})
    return {
        "visible_state_wall_seconds": dict(exclusive),
        "overlapping_secondary_wall_seconds": dict(overlap),
        "ready_queue_peak": max((e["readyDepth"] for e in summary["scheduler_events"]), default=None),
        "reserved_scratch_peak_by_root_index_bytes": totals,
        "fresh_candidate_results_by_phase": dict(Counter(phase for _, _, phase in candidates)),
        "rolling_windows": windows,
        "limits": [
            "Wall categories report observable spans using fixed precedence, rather than a causal dependency graph.",
            "Native evaluator process time includes initialization, mapping, transfers, inference, and reduction.",
            "Ready wait reflects MagicQuant scheduling. Device busy samples separately describe shared hardware.",
            "Candidate completion and pack publication are assigned to their ending window.",
            "Scratch peaks include only reservations with a corresponding cleanup receipt."
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--window-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.window_seconds <= 0:
        parser.error("--window-seconds must be positive")
    result = measured_windows(profiling.summarize(args.trace), args.window_seconds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
