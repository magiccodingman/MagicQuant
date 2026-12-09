#!/usr/bin/env python3
"""Summarize matched MagicQuant CLI lifecycle captures without reading GGUF payloads."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


def elapsed_seconds(line):
    seconds = 0.0
    for field in line.rsplit(": ", 1)[1].split(":"):
        seconds = 60 * seconds + float(field)
    return seconds


def summarize(directory):
    rows = []
    telemetry = directory / "telemetry.tsv"
    if telemetry.exists():
        for line in telemetry.read_text().splitlines():
            columns = line.split("\t")
            if len(columns) != 5 or len(columns[4].split()) < 7:
                continue  # The writer may be between fields when a run is still active.
            timestamp, busy, vram, scratch, disk = columns
            stats = disk.split()
            rows.append((float(timestamp), int(busy), int(vram), int(scratch), int(stats[2]), int(stats[6])))

    benchmark_root = directory / "model/MagicQuant/Benchmarks"
    references = {}
    for path in sorted((benchmark_root / "BF16" / "logits").glob("kld_logits_*.evidence.json")):
        domain = path.name.removeprefix("kld_logits_").removesuffix(".evidence.json")
        references[domain] = json.loads(path.read_text())
    measured = []
    standalone = []
    for path in sorted(benchmark_root.rglob("bench_metrics.json")):
        metrics = json.loads(path.read_text())
        general = metrics.get("Perplexity", {}).get("general", {})
        if general.get("Kld") is not None:
            relative = path.relative_to(benchmark_root)
            observation = {"artifact": relative.parts[0], "kld": general["Kld"],
                           "ppl": general.get("Ppl"), "serialized_bytes": metrics.get("ModelSizeBytes")}
            if len(relative.parts) == 2:
                measured.append(observation)
            elif "standalone-verification" in relative.parts:
                standalone.append({**observation, "metrics": str(relative)})

    stages = defaultdict(list)
    stage_files = sorted((directory / "model/MagicQuant/Logs/Quantization").glob("*.stages.json"))
    for path in stage_files:
        receipt = json.loads(path.read_text())
        for name, milliseconds in receipt["StageMilliseconds"].items():
            stages[name].append(milliseconds / 1000)

    run_time = {}
    time_file = directory / "lifecycle.time"
    if time_file.exists():
        for line in time_file.read_text().splitlines():
            if "Elapsed (wall clock)" in line:
                run_time["wall_seconds"] = elapsed_seconds(line)
            elif "Maximum resident set size" in line:
                run_time["max_single_process_rss_kib"] = int(line.rsplit(": ", 1)[1])

    status_file = directory / "exit-code"
    status = int(status_file.read_text()) if status_file.exists() else None
    pipeline = directory / "pipeline.log"
    requests = len(re.findall(r"Physical quantization request \d+/\d+", pipeline.read_text())) if pipeline.exists() else 0
    survivor_path = directory / "output/magicquant-manifest/magicquant.final-survivors.json"

    return {
        "status": "running or incomplete" if status is None else ("success" if status == 0 else "failed"),
        "exit_code": status,
        **run_time,
        "physical_quantization_requests_logged": requests,
        "general_comparison_count": len(measured),
        "general_comparisons_per_hour": len(measured) * 3600 / run_time["wall_seconds"]
        if status == 0 and run_time.get("wall_seconds", 0) > 0 else None,
        "reference_receipts": references,
        "general_comparisons": measured,
        "standalone_general_comparisons": standalone,
        "stage_seconds": {name: {"observations": len(values), "median": median(values)}
                          for name, values in sorted(stages.items())},
        "sample_count": len(rows),
        "sample_span_seconds": rows[-1][0] - rows[0][0] if rows else None,
        "peak_sampled_gpu_vram_bytes": max((row[2] for row in rows), default=None),
        "peak_sampled_scratch_apparent_bytes": max((row[3] for row in rows), default=None),
        "gpu_busy_samples_below_5_percent": sum(row[1] < 5 for row in rows),
        "device_read_bytes_during_sample_span": 512 * (rows[-1][4] - rows[0][4]) if rows else None,
        "device_write_bytes_during_sample_span": 512 * (rows[-1][5] - rows[0][5]) if rows else None,
        "final_survivors": json.loads(survivor_path.read_text()) if survivor_path.exists() else None,
    }



def summarize_worker_overlap(sample_path):
    """Count sampled simultaneous owned encoder and evaluator worker processes."""
    counts = defaultdict(lambda: {"samples": 0, "encoder_samples": 0,
                                  "evaluator_samples": 0, "overlap_samples": 0})
    for line in sample_path.read_text().splitlines():
        try:
            sample = json.loads(line)
        except json.JSONDecodeError:
            continue  # A live sample may be incomplete.
        if sample["mode"] not in ("conventional", "graph-overlap"):
            raise ValueError("Unknown lifecycle arm in worker samples.")
        engines = {worker["engine"] for worker in sample["workers"]}
        encoding = "llama-quantize" in engines
        evaluating = bool(engines & {"llama-perplexit", "llama-perplexity"})
        arm = counts[sample["mode"]]
        arm["samples"] += 1
        arm["encoder_samples"] += encoding
        arm["evaluator_samples"] += evaluating
        arm["overlap_samples"] += encoding and evaluating
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--owned-worker-samples", type=Path,
                        help="Optional JSONL process snapshots for the two run arms.")
    args = parser.parse_args()
    report = {
        "scope": "Sequential runs. Device I/O includes unrelated activity. GPU, scratch, and device values are sampled.",
        "runs": {mode: summarize(args.run_root / mode) for mode in ("conventional", "graph-overlap")},
    }
    if args.owned_worker_samples is not None:
        report["owned_worker_overlap"] = summarize_worker_overlap(args.owned_worker_samples)
    if all(run["status"] == "success" for run in report["runs"].values()):
        conventional, graph = report["runs"].values()
        before = {row["artifact"]: row for row in conventional["general_comparisons"]}
        after = {row["artifact"]: row for row in graph["general_comparisons"]}
        common = before.keys() & after.keys()
        def finalists(run):
            return {(row["key"], row["sizeBytes"], row["kld"], row["ppl"]) for row in run["final_survivors"] or []}
        report["matched"] = {
            "matching_reference_receipts": {
                domain: conventional["reference_receipts"].get(domain) == graph["reference_receipts"].get(domain)
                for domain in sorted(conventional["reference_receipts"].keys() | graph["reference_receipts"].keys())
            },
            "common_discovery_comparisons": len(common),
            "identical_common_measurements": sum(before[name] == after[name] for name in common),
            "conventional_only": sorted(before.keys() - after.keys()),
            "graph_only": sorted(after.keys() - before.keys()),
            "identical_survivor_keys_sizes_and_metrics": bool(finalists(conventional)) and finalists(conventional) == finalists(graph),
            "wall_seconds_delta": graph["wall_seconds"] - conventional["wall_seconds"],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
