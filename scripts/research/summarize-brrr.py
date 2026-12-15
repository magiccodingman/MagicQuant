#!/usr/bin/env python3
"""Report Brrr v1.2 metrics supported by opt-in pipeline traces."""
import argparse
from collections import Counter, defaultdict
from importlib.machinery import SourceFileLoader
import json
import statistics
from pathlib import Path

profile = SourceFileLoader("pipeline_profile", str(Path(__file__).with_name(
    "summarize-pipeline-trace.py"))).load_module()
throughput = SourceFileLoader("throughput_profile", str(Path(__file__).with_name(
    "summarize-throughput.py"))).load_module()



def lease_occupancy(events, start, end):
    fields = ("activeGpuLeases", "activeCpuLeases")
    if not events or any(field not in event for event in events for field in (*fields, "readyDepth")):
        return {"value": None, "reason": "Complete scheduler lease counters were unavailable."}
    if any(events[-1][field] != 0 for field in (*fields, "readyDepth")):
        return {"value": None, "reason": "The trace did not observe an empty scheduler after its last lease."}
    boundaries = [*events, {"seconds": end}]
    totals = dict.fromkeys(fields, 0.0)
    ready_wall = ready_waiter_seconds = 0.0
    for current, following in zip(boundaries, boundaries[1:]):
        duration = max(0.0, min(end, following["seconds"]) - max(start, current["seconds"]))
        for field in fields:
            totals[field] += duration * current[field]
        depth = current["readyDepth"]
        if depth > 0:
            ready_wall += duration
            ready_waiter_seconds += depth * duration
    return {"gpu_lease_seconds": totals["activeGpuLeases"],
            "cpu_lease_seconds": totals["activeCpuLeases"],
            "ready_queue_wall_seconds": ready_wall,
            "ready_queue_waiter_seconds": ready_waiter_seconds,
            "scope": ("Lease time can include preparation or validation. Queue depth counts waiting requests "
                      "and does not establish physical capacity or scientific eligibility.")}

def summarize(path, width, runway_path=None):
    summary = profile.summarize(path)
    raw = [json.loads(line)["value"] for line in path.open(encoding="utf-8")]
    clock = next(row for row in raw if row["eventType"] == "run")
    frequency = clock["frequency"]
    root = next(row for row in raw if row.get("name") == "pipeline" and row.get("parent") is None)

    def seconds(tick):
        return (tick - root["start"]) / frequency

    def point(name):
        return next((seconds(row["tick"]) for row in raw
                     if row["eventType"] == "point" and row["name"] == name), None)

    rows = summary["timeline"]
    candidates = {row["id"]: row for row in rows if row["stage"] == "candidate.evaluate"}
    ids = {row["id"]: row for row in rows}

    def candidate_parent(row):
        parent = row["parent"]
        while parent in ids:
            if ids[parent]["stage"] == "benchmark.selected-paired-control":
                return None
            if parent in candidates:
                return parent
            parent = ids[parent]["parent"]
        return None

    starts = {row["parent"]: row for row in raw if row.get("name") == "brrr.batch-request-start"}
    issued = {}
    for row in raw:
        if row.get("name") != "brrr.batch-requests-issued":
            continue
        outcome = row["outcome"]
        available = outcome.get("verifiedEncodings")
        start = starts.get(row["parent"])
        if start is not None and (start["tick"] > row["tick"] or
                                  start["outcome"]["candidates"] != outcome["candidates"]):
            raise ValueError("Batch request boundary does not match its inventory observation.")
        issued[row["parent"]] = (seconds((start or row)["tick"]), Counter(outcome["candidates"]),
                                 outcome.get("sourceSha256"), set(available) if available is not None else None)

    actionable = [row for row in raw if row.get("name") == "brrr.batch-actionable"]
    actionable_candidates = defaultdict(lambda: defaultdict(list))
    for row in actionable:
        for key in row["outcome"]["candidates"]:
            actionable_candidates[row["parent"]][key].append(seconds(row["tick"]))

    def request_boundary(candidate):
        parent = candidate["parent"]
        while parent in ids:
            if parent in issued:
                request = issued[parent]
                return request if request[1][candidate["correlation"]] == 1 else None
            parent = ids[parent]["parent"]
        return None

    def queued_delay(candidate):
        request = request_boundary(candidate)
        return candidate["start_seconds"] - request[0] if request is not None else None

    observed_queue_delays = [delay for row in candidates.values() if (delay := queued_delay(row)) is not None]

    actionable_waits = []
    for row in candidates.values():
        parent = row["parent"]
        while parent in ids and parent not in actionable_candidates:
            parent = ids[parent]["parent"]
        edges = actionable_candidates.get(parent, {}).get(row["correlation"], [])
        if len(edges) == 1 and edges[0] <= row["start_seconds"]:
            actionable_waits.append(row["start_seconds"] - edges[0])

    scorer = {}
    for row in rows:
        outcome = row.get("outcome") or {}
        if (row["stage"] == "native.process" and outcome.get("executable") == "llama-perplexity"
                and outcome.get("exitCode") == 0 and (parent := candidate_parent(row)) is not None):
            scorer.setdefault(parent, []).append((row["start_seconds"], row["end_seconds"]))

    def window(start, end):
        if start is None or end is None or end <= start:
            return {"value": None, "reason": "Missing or empty observation boundary."}
        types = Counter()
        fresh_identities = set()
        occupancy = []
        for key, candidate in candidates.items():
            route = (candidate.get("outcome") or {}).get("route")
            if route in ("ordinary", "selected-fresh") and key in scorer:
                occupancy.extend((max(a, start), min(b, end)) for a, b in scorer[key]
                                 if a < end and b > start)
            if not start < candidate["end_seconds"] <= end:
                continue
            if route in ("ordinary", "selected-fresh") and key in scorer:
                identity = (candidate.get("outcome") or {}).get("recipe") or candidate["correlation"]
                types["fresh_requests"] += 1
                if identity is not None:
                    fresh_identities.add(identity)
            elif route in ("selected-reuse", "benchmark-reuse", "benchmark-reuse-after-scratch"):
                types["reused_requests"] += 1
            elif route == "failed":
                types["failed_requests"] += 1
            else:
                types["requests_without_confirmed_fresh_score"] += 1
        duration = end - start
        return {
            "start_seconds": start, "end_seconds": end, "duration_seconds": duration,
            "fresh_requests": types["fresh_requests"],
            "distinct_reported_candidate_identities": len(fresh_identities),
            "reused_requests": types["reused_requests"], "failed_requests": types["failed_requests"],
            "requests_without_confirmed_fresh_score": types["requests_without_confirmed_fresh_score"],
            "BT_fresh_requests_per_hour": 3600 * types["fresh_requests"] / duration,
            "scheduler_lease_occupancy": lease_occupancy(summary["scheduler_events"], start, end),
            "evaluator_process_occupancy_proxy_percent": 100 * profile.union_length(occupancy) / duration,
        }

    snapshots = [row for row in raw if row.get("name") == "brrr.calibrated-readiness"]
    demand = {row["parent"]: row["outcome"] for row in raw if row.get("name") == "brrr.calibrated-demand"}

    def tensor_window(start, end):
        found = [row for row in snapshots if start <= seconds(row["tick"]) < end]
        outcomes = [row["outcome"] for row in found]
        request_delays = []
        issued_required = issued_ready = issued_observations = 0
        for row in found:
            candidate = candidates.get(candidate_parent(row))
            if candidate is None:
                continue
            request_delays.append(seconds(row["tick"]) - candidate["start_seconds"])
            request = request_boundary(candidate)
            outcome = row["outcome"]
            demands = outcome.get("encodingDemands")
            if (request is None or request[3] is None or request[2] != outcome.get("sourceSha256") or demands is None):
                continue
            required_bytes = outcome["unchangedSourceBytes"] + sum(demand["bytes"] for demand in demands)
            if required_bytes != outcome["requiredLogicalBytes"]:
                raise ValueError("Request encoding demands do not match the logical byte total.")
            issued_required += required_bytes
            issued_ready += outcome["unchangedSourceBytes"] + sum(demand["bytes"] for demand in demands
                                                                 if demand["contract"] in request[3])
            issued_observations += 1
        required = sum(o["requiredLogicalBytes"] for o in outcomes)
        ready_bytes = sum(o["unchangedSourceBytes"] + o["readyEncodedBytes"] for o in outcomes)
        resolved_demands = [demand.get(row["parent"], {"logicalEncodingBytes": 0})
                            for row in found if row["parent"] in demand or
                            row["outcome"]["unresolvedEncodingBytes"] == 0]
        missing = sum(o["logicalEncodingBytes"] for o in resolved_demands)
        return {
            "first_contract_lookup_snapshots": len(found),
            "request_issuance_inventory_readiness": {
                "scope": "Pre-preparation inventory scan. Its result is not an atomic snapshot at issuance.",
                "observations": issued_observations,
                "required_logical_bytes": issued_required,
                "verified_ready_logical_bytes": issued_ready,
                "verified_ready_byte_lower_bound_percent": 100*issued_ready/issued_required if issued_required else None,
            },
            "candidate_request_to_first_lookup_seconds": {
                "observations": len(request_delays),
                "unlinked_snapshots": len(found) - len(request_delays),
                "p50": statistics.median(request_delays) if request_delays else None,
                "p95": profile.percentile(request_delays, .95) if request_delays else None,
                "max": max(request_delays, default=None),
            },
            "required_logical_bytes": required,
            "ready_logical_bytes": ready_bytes,
            "first_lookup_ready_byte_percent": 100*ready_bytes/required if required else None,
            "new_encoding_logical_bytes": missing,
            "demand_snapshot_count": len(resolved_demands),
            "new_encoding_byte_percent":
                100*missing/required if required and len(resolved_demands) == len(found) else None,
            "ready_encoding_contracts": sum(o["readyEncodingContracts"] for o in outcomes),
            "required_encoding_contracts": sum(o["requiredEncodingContracts"] for o in outcomes),
            "per_snapshot_ready_byte_percent": [
                100*(o["unchangedSourceBytes"]+o["readyEncodedBytes"])/o["requiredLogicalBytes"]
                for o in outcomes if o["requiredLogicalBytes"]],
        }

    ready = point("brrr.discovery-ready")
    finalization = point("brrr.finalization-start")
    complete = next((seconds(row["tick"]) for row in reversed(raw) if row["eventType"] == "status"), None)
    research = next((row for row in rows if row["stage"] == "brrr.research-production-panel"), None)
    ordinary_end = research["start_seconds"] if research else complete
    last_score = max((row["end_seconds"] for row in candidates.values()
                      if ordinary_end is None or row["end_seconds"] <= ordinary_end), default=None)
    tensor_rolling = []
    if complete is not None:
        for i in range(int(complete // width) + 1):
            start, end = i*width, min(complete, (i+1)*width)
            if end > start:
                tensor_rolling.append({"performance": window(start, end), "readiness": tensor_window(start,end)})
    runway = {
        "BR": {"value": None, "reason": "No matching prospective forecast receipt supplied."},
        "PED": {"value": None, "reason": "No measured remaining encoding costs by actionable upcoming cohort."},
        "PPD": {"value": None, "reason": "No measured remaining critical path for the next compatible candidate."},
        "PS": {"value": None, "reason": "Requires runway and preparation estimates for the same candidate and capacity opening."},
    }
    if runway_path is not None:
        forecast = [json.loads(line) for line in runway_path.open(encoding="utf-8")]
        paired = [row for row in forecast if row["kind"] == "outcome" and
                  row["model_issued_ns"] < row["actual_release_ns"]]
        errors = [row["error_seconds"] for row in paired]
        runway["BR"] = {
            "mode": "prospective single-slot conditional release forecast",
            "model": next((row for row in forecast if row["kind"] == "model"), None),
            "predictions": sum(row["kind"] == "prediction" for row in forecast),
            "validated_pairs": len(paired),
            "release_with_no_ready_replacement": sum(row["conditional_capacity_gap_observable"] for row in paired),
            "median_signed_error_seconds": statistics.median(errors) if errors else None,
            "median_absolute_error_seconds": statistics.median(map(abs, errors)) if errors else None,
            "p95_absolute_error_seconds": profile.percentile(list(map(abs, errors)), .95) if errors else None,
            "scope": "An observed release is not evidence of preparation starvation. Actual availability can change.",
        }
        for item in tensor_rolling:
            phase = item["performance"]
            item["runway_forecast_outcomes"] = [row for row in paired if phase["start_seconds"] <= seconds(
                (row["model_issued_ns"] - clock["origin"]) * frequency / 1e9) < phase["end_seconds"]]
    archival_windows = [
        window(row["start_seconds"], row["end_seconds"])
        for row in rows
        if row["stage"] == "candidate.batch"
        and (row.get("outcome") or {}).get("phase") == "Archival isolation coverage samples"
    ]
    full_tensor_window = tensor_window(0, complete) if complete is not None else None
    issuance_observed = (full_tensor_window is not None and
                         full_tensor_window["request_issuance_inventory_readiness"]["observations"] > 0)
    return {
        "standard_version": "1.2",
        "request_boundary_coverage": {
            "pre_snapshot_batches": len(issued.keys() & starts.keys()),
            "legacy_post_snapshot_batches": len(issued.keys() - starts.keys()),
        },
        "predictive_readiness": runway,
        "boundaries": {"discovery_ready": ready, "last_discovery_result": last_score,
                       "finalization_start": finalization, "invocation_end": complete},
        "full_lifecycle": window(0, complete),
        "bootstrap": window(0, ready),
        "discovery": window(ready, last_score),
        "archival_isolation_coverage": archival_windows,
        "finalization": window(finalization, ordinary_end),
        "ordinary_invocation": window(0, ordinary_end),
        "experimental_panel": window(research["start_seconds"], research["end_seconds"]) if research else None,
        "discovery_finalization_overlap_seconds":
            max(0, last_score - finalization) if last_score is not None and finalization is not None else None,
        "mature_discovery": {"value": None, "reason":
            "A supplied, stable, high-hit interval requires independently evidenced eligible slot-time."},
        "issued_batch_to_evaluation_seconds": {
            "observations": len(observed_queue_delays),
            "p50": statistics.median(observed_queue_delays) if observed_queue_delays else None,
            "p95": profile.percentile(observed_queue_delays, .95) if observed_queue_delays else None,
            "max": max(observed_queue_delays, default=None),
        },
        "actionable_batch_to_evaluation_seconds": {
            "observed_stage_edges": len(actionable),
            "observations": len(actionable_waits),
            "p50": statistics.median(actionable_waits) if actionable_waits else None,
            "p95": profile.percentile(actionable_waits, .95) if actionable_waits else None,
            "scope": "Matched dispatchable plan to evaluation start. Capacity and fresh score eligibility are separate.",
        },
        "tensor_readiness": {
            "scope": "Calibrated encoding contracts and verified local inventory. Readiness excludes unverified locations.",
            "full_lifecycle": full_tensor_window,
            "bootstrap": tensor_window(0, ready) if ready is not None else None,
            "discovery": tensor_window(ready, last_score) if ready is not None and last_score is not None else None,
            "finalization": tensor_window(finalization, ordinary_end) if finalization is not None and ordinary_end is not None else None,
            "rolling": tensor_rolling,
            "TRR_at_candidate_request": {"value": None, "reason": (
                "The matched issuance snapshots cover only verified local inventory."
                if issuance_observed else
                "No source-matched issuance inventory and later demand were observed in the complete lifecycle."
            )},
            "HRR": {"value": None, "reason": "No compatible per-payload host page residency snapshot."},
            "DRR": {"value": None, "reason": "Device-wide memory counters cannot attest per-payload residency."},
            "work_weighted_readiness": {"value": None, "reason": "No validated per-contract cost model."},
        },
        "BDC": {"value": None, "reason": "Pipeline events do not bound native useful inference."},
        "BFE": {"value": None, "reason": "Trace does not observe resource-feasible slot capacity and scientific eligibility continuously."},
        "BS": {"value": None, "reason": "Ready events do not distinguish ineligible capacity from upstream starvation."},
        "BSR": {"value": None, "reason": "Requires an independently matched empirical evaluator ceiling."},
        "rolling": throughput.measured_windows(summary, width),
        "limits": [
            "Fresh requests need candidate completion and a successful scorer child. Ordinary proof controls are excluded.",
            "Distinct reported identities are recipe hashes or candidate keys, not proven distinct scientific identities.",
            "Repeat and failure counts cover observable candidate requests, not all lower-level evaluator retries.",
            "Archival isolation coverage has its own windows and is also included in the discovery lifecycle.",
            "Legacy traces may lack explicit readiness and finalization boundaries.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--window-seconds", type=float, default=30)
    parser.add_argument("--runway-receipt", type=Path)
    args = parser.parse_args()
    if args.window_seconds <= 0:
        parser.error("--window-seconds must be positive")
    print(json.dumps(summarize(args.trace, args.window_seconds, args.runway_receipt), indent=2))
