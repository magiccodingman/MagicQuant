#!/usr/bin/env python3
"""Compare fresh and warm MagicQuant graph arms without reading model payloads."""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import os
from pathlib import Path


def module(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    return implementation


def evidence(trace):
    rows = trace["timeline"]
    parents = {row["id"]: row for row in rows}
    phase_coverage = defaultdict(Counter)
    batch_requests = defaultdict(Counter)
    encodings = defaultdict(Counter)
    per_tensor_work_ns = Counter()
    fallbacks = Counter()
    fallback_candidates = Counter()
    artifacts = Counter()
    attested_recipes = Counter()
    composed_recipes = Counter()
    probe_constructions = Counter()
    selected_declines = Counter()
    materializations_by_phase = defaultdict(Counter)
    selected_descriptors = Counter()
    for row in rows:
        outcome = row["outcome"] or {}
        parent = parents.get(row["parent"])
        while parent is not None and parent["stage"] != "candidate.batch":
            parent = parents.get(parent["parent"])
        phase = "outside batch" if parent is None else ((parent["outcome"] or {}).get("phase") or "unnamed batch")
        if row["stage"] == "candidate.batch":
            counts = batch_requests[outcome.get("phase") or "unnamed batch"]
            for key in ("Requested", "Completed", "Skipped", "Failed"):
                counts[key.lower()] += outcome.get(key, 0)
        elif row["stage"] == "candidate.evaluate":
            phase_coverage[phase][outcome.get("route", "unrecorded")] += 1
            if outcome.get("route") == "ordinary":
                fallback_candidates[outcome.get("reason") or "unrecorded"] += 1
                artifacts[outcome.get("artifact") or "unrecorded"] += 1
        elif row["stage"] == "graph.resolve-construction" and "reason" in outcome:
            fallbacks[outcome["reason"]] += 1
        elif row["stage"] == "graph.resolve-construction" and outcome.get("route") == "attested":
            attested_recipes[outcome["recipe"]] += 1
        elif row["stage"] == "graph.compose-calibrated":
            if "recipe" in outcome:
                composed_recipes[outcome["recipe"]] += 1
            elif "reason" in outcome:
                fallbacks[outcome["reason"]] += 1
        elif row["stage"] == "hardware.probe-construction" and "route" in outcome:
            probe_constructions[outcome["route"]] += 1
        elif row["stage"] == "benchmark.selected" and "reason" in outcome:
            selected_declines[outcome["reason"]] += 1
        elif row["stage"] == "graph.standalone-export":
            materializations_by_phase[phase]["attempted"] += 1
            if "bytes" in outcome:
                materializations_by_phase[phase]["verified"] += 1
                materializations_by_phase[phase]["serialized_bytes"] += outcome["bytes"]
        elif row["stage"] == "graph.prepare-selected" and "ranges" in outcome:
            selected_descriptors["prepared"] += 1
            for key in ("ranges", "preferredRanges", "donorFiles"):
                selected_descriptors[key] += outcome[key]
        elif row["stage"] == "encoding.calibrated-batch" and outcome:
            target = encodings[phase]
            target["batches"] += 1
            target["contract_hits"] += outcome.get("hits", 0)
            target["contract_misses"] += outcome.get("misses", 0)
            target["pack_serialized_bytes"] += outcome.get("bytes", 0)
            if native := outcome.get("native"):
                per_tensor_work_ns["fsyncNs"] += native.get("fsyncNs", 0)
                for tensor in native.get("tensors", ()):
                    for field in ("verifyNs", "decodeNs", "imatrixNs", "encodeNs", "writeNs"):
                        per_tensor_work_ns[field] += tensor.get(field, 0)
    return {
        "candidate_routes_by_phase": dict(phase_coverage),
        "candidate_batch_requests_by_phase": dict(batch_requests),
        "attested_recipe_resolutions": dict(attested_recipes),
        "calibrated_recipe_compositions": dict(composed_recipes),
        "hardware_probe_constructions": dict(probe_constructions),
        "selected_evaluation_declines": dict(selected_declines),
        "graph_exports_by_phase": dict(materializations_by_phase),
        "selected_descriptor_preparations": dict(selected_descriptors),
        "calibrated_encodings_by_phase": dict(encodings),
        "construction_declines": dict(fallbacks),
        "ordinary_candidate_reasons": dict(fallback_candidates),
        "ordinary_candidate_artifacts": dict(artifacts),
        "native_pack_work_seconds": {k.removesuffix("Ns"): v / 1e9 for k, v in per_tensor_work_ns.items()},
        "native_candidate_overlap": trace["candidate_native_overlap"],
        "native_subprocesses_by_executable": trace["native_by_executable"],
        "setup_timings": {key: value for key, value in trace["stages"].items()
                          if key in {"source.prepare", "inventory.initialize-and-index", "imatrix.ensure",
                                     "hardware.plan", "reference.prepare", "baseline.provider-directory"}},
        "finalist_timings": {key: value for key, value in trace["stages"].items() if key.startswith("finalist.")},
        "trace_root_seconds": trace["observed_wall_seconds"],
        "trace_root_unattributed_seconds": trace["root_unattributed_seconds"],
    }


def standalone_measurements(arm):
    """Retain repeats and ignore only the random receipt directory names."""
    return sorted((item["artifact"], item["serialized_bytes"], item["kld"], item["ppl"])
                  for item in arm["standalone_general_comparisons"])


def measured_frontier(directory):
    path = directory / "output/magicquant-manifest/magicquant.measured-frontier.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text())
    frontier = {}
    for row in manifest["measurements"]:
        if row["onUnspacedFrontier"]:
            observation = row["observation"]
            frontier[observation["key"]] = {
                field: observation[field] for field in ("sizeBytes", "kld", "ppl")
            }
    if len(frontier) != manifest["unspacedFrontierCount"]:
        raise ValueError(f"Measured frontier count disagrees with its rows: {path}")
    return frontier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Parent directory containing matched-A through matched-D.")
    parser.add_argument("--extra-run", action="append", default=[], type=Path,
                        help="Analyze an additional run against A under its directory name.")
    args = parser.parse_args()
    lifecycle = module("summarize-tensor-graph-lifecycle")
    profiling = module("summarize-pipeline-trace")
    runs = {}
    before = {}
    directories = [(letter, args.experiment / f"matched-{letter}") for letter in "ABCD"]
    directories.extend((run.name, run) for run in args.extra_run)
    for label, directory in directories:
        if label in runs:
            parser.error(f"Duplicate run label: {label}")
        if not (directory / "exit-code").is_file():
            continue
        arm = lifecycle.summarize(directory)
        arm["unspaced_measured_frontier"] = measured_frontier(directory)
        if (directory / "trace.jsonl").is_file():
            try:
                arm.update(evidence(profiling.summarize(directory / "trace.jsonl")))
            except ValueError as error:
                arm["trace_error"] = str(error)
        if (directory / "resources.jsonl").is_file():
            arm["resources"] = profiling.summarize_resources(
                directory / "resources.jsonl", os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE"))
        current = {row["artifact"]: row for row in arm["general_comparisons"]}
        if label == "A":
            before = current
        if before:
            comparison = runs.get("A", arm)
            standalone = standalone_measurements(arm)
            arm["comparison_with_A"] = {
                "missing": sorted(before.keys() - current.keys()),
                "extra": sorted(current.keys() - before.keys()),
                "differences": [name for name in sorted(before.keys() & current.keys()) if before[name] != current[name]],
                "references_equal": arm["reference_receipts"] == comparison["reference_receipts"],
                "survivors_equal": arm["final_survivors"] == comparison["final_survivors"],
                "standalone_measurements_equal": bool(standalone) and standalone == standalone_measurements(comparison),
                "measured_frontier_equal": arm["unspaced_measured_frontier"] is not None and
                    arm["unspaced_measured_frontier"] == comparison["unspaced_measured_frontier"],
            }
        runs[label] = arm
    print(json.dumps({"arms": runs, "limits": [
        "Counts read from retained metrics and trace describe different evidence units.",
        "Projected bytes, process I/O and device-wide observations are separate.",
        "Summed native tensor work is not a dependency critical path.",
    ]}, indent=2))


if __name__ == "__main__":
    main()
