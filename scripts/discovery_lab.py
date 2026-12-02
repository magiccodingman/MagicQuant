#!/usr/bin/env python3
"""Offline, bounded experimental design for MagicQuant's exact tensor recipes.

No model execution, downloads, or third-party packages. Plans are immutable inputs;
failed processes never become quality labels; replay exposes only acquired labels.
See docs/discovery-lab.md for the protocol and the limits of observed-pool replay.
"""
from __future__ import annotations

import argparse
import copy
import fnmatch
import hashlib
import itertools
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

VERSION = 1
PARTITIONS = ("discovery", "validation", "holdout")
MAX_RECIPES = 10000


class ProtocolError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def parse_json(text):
    def reject_constant(value):
        raise ProtocolError(f"Non-finite JSON number: {value}")
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def number(value, name, *, minimum=0):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= minimum,
            f"{name} must be a finite number >= {minimum}")
    return value


def positive_int(value, name, *, maximum=None):
    require(type(value) is int and value > 0, f"{name} must be a positive integer")
    require(maximum is None or value <= maximum, f"{name} exceeds {maximum}")
    return value


def sha(value, name):
    require(isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            f"{name} must be a lowercase SHA-256 digest of the actual input")
    return value


def validate_protocol(spec):
    require(spec.get("schema_version") == VERSION, "Unsupported specification version")
    require(isinstance(spec.get("campaign_id"), str) and spec["campaign_id"].strip(),
            "campaign_id is required")
    artifact = spec.get("artifact_context", {})
    for name in ("source_weights_sha256", "quantizer_sha256"):
        sha(artifact.get(name), name)
    require("imatrix_sha256" in artifact, "Explicit imatrix_sha256 (digest or null) is required")
    if artifact["imatrix_sha256"] is not None:
        sha(artifact["imatrix_sha256"], "imatrix_sha256")
    require(isinstance(artifact.get("quantizer_options"), dict), "quantizer_options object is required")
    require(type(spec.get("allow_protected_changes", False)) is bool, "allow_protected_changes must be boolean")
    protected = spec.get("protected_types", ["F32"])
    require(isinstance(protected, list) and all(isinstance(t, str) and t for t in protected),
            "protected_types must be an array of tensor type names")
    contexts = spec.get("evaluation_contexts", {})
    require(set(contexts) == set(PARTITIONS), "Separate discovery, validation, and holdout contexts are required")
    for partition, context in contexts.items():
        for name in ("chunks_sha256", "tokenizer_sha256", "reference_sha256", "evaluator_sha256"):
            sha(context.get(name), f"{partition}.{name}")
        positive_int(context.get("context_length"), "context_length")
        positive_int(context.get("token_budget"), "token_budget")
        require(bool(context.get("numerical_topology")), "numerical_topology is required")
        require(context.get("sample_policy") in ("fixed", "nested_prefix"),
                "sample_policy must be fixed or nested_prefix")
    require(len({x["chunks_sha256"] for x in contexts.values()}) == 3,
            "Partitions must have distinct chunk fingerprints; labels alone do not separate data")
    ceilings = spec.get("byte_ceilings", [])
    require(isinstance(ceilings, list) and ceilings, "Predeclared byte_ceilings are required")
    for ceiling in ceilings:
        positive_int(ceiling, "byte ceiling")


def normalize_map(tensors):
    require(isinstance(tensors, dict) and tensors, "An exact tensor map is required")
    result = {}
    for name, kind in tensors.items():
        require(isinstance(name, str) and name and not any(c in name for c in "\r\n\0"),
                "Invalid tensor name")
        require(isinstance(kind, str) and kind.strip(), f"Missing tensor type: {name}")
        kind = kind.strip().upper()
        require(all(c.isalnum() or c == "_" for c in kind), f"Invalid tensor type: {kind}")
        result[name] = kind
    return dict(sorted(result.items()))


def plan_experiment(source, spec):
    validate_protocol(spec)
    artifacts = source.get("Artifacts", [])
    require(artifacts, "Source must be a MagicQuant clone manifest with Artifacts")
    by_name = {}
    for artifact in artifacts:
        name = artifact.get("FileName")
        require(isinstance(name, str) and name and name not in by_name, "Artifact names must be unique")
        by_name[name] = dict(artifact, TensorTypes=normalize_map(artifact.get("TensorTypes")))
    base = by_name.get(spec.get("base_artifact"))
    require(base is not None, "base_artifact is not in the source manifest")
    base_map = base["TensorTypes"]
    dimensions = spec.get("dimensions", [])
    require(isinstance(dimensions, list) and 1 <= len(dimensions) <= 8,
            "Choose 1 to 8 non-overlapping experimental dimensions")
    max_recipes = positive_int(spec.get("max_recipes", 64), "max_recipes", maximum=MAX_RECIPES)
    occupied, names, prepared = set(), set(), []
    for dimension in dimensions:
        name = dimension.get("name")
        require(isinstance(name, str) and name and name not in names, "Dimension names must be unique")
        names.add(name)
        patterns = dimension.get("tensor_patterns", [])
        require(isinstance(patterns, list) and patterns and all(isinstance(p, str) and p for p in patterns),
                f"{name}: tensor_patterns must be nonempty globs")
        selected = sorted(t for t in base_map if any(fnmatch.fnmatchcase(t, p) for p in patterns))
        require(selected, f"{name}: patterns matched no tensors")
        require(not occupied.intersection(selected), f"{name}: overlapping dimensions confound the factorial design")
        occupied.update(selected)
        states, state_names = [], set()
        for state in dimension.get("states", []):
            state_name = state.get("name")
            require(isinstance(state_name, str) and state_name and state_name not in state_names,
                    f"{name}: state names must be unique")
            state_names.add(state_name)
            donor = base if state.get("donor_artifact") == "$base" else by_name.get(state.get("donor_artifact"))
            require(donor is not None, f"{name}/{state_name}: donor artifact is missing")
            require(set(donor["TensorTypes"]) == set(base_map),
                    f"{name}/{state_name}: donor and base have different tensor names")
            overrides = {t: donor["TensorTypes"][t] for t in selected}
            protected = {t.strip().upper() for t in spec.get("protected_types", ["F32"])}
            require(spec.get("allow_protected_changes", False) or not any(
                base_map[t] in protected and overrides[t] != base_map[t] for t in selected),
                f"{name}/{state_name}: a protected tensor would change; choose narrower patterns")
            states.append({"name": state_name, "donor_artifact": donor["FileName"], "overrides": overrides})
        require(len(states) >= 2, f"{name}: at least two states are required")
        require(all(states[0]["overrides"][t] == base_map[t] for t in selected),
                f"{name}: first state must preserve the incumbent")
        prepared.append({"name": name, "tensors": selected, "states": states})
    cell_count = math.prod(len(d["states"]) for d in prepared)
    require(cell_count <= max_recipes,
            f"Factorial has {cell_count} cells, exceeding predeclared cap {max_recipes}; reduce the design")
    candidates = {}
    for state_tuple in itertools.product(*(d["states"] for d in prepared)):
        tensor_map, assignments = dict(base_map), {}
        for dimension, state in zip(prepared, state_tuple):
            tensor_map.update(state["overrides"])
            assignments[dimension["name"]] = state["name"]
        candidate_id = digest(tensor_map)
        if candidate_id not in candidates:
            candidates[candidate_id] = {
                "candidate_id": candidate_id,
                "file_name": f"mq-experiment-{candidate_id}.gguf",
                "tensor_types": dict(sorted(tensor_map.items())),
                "assignments": [],
                "matches_source_artifacts": sorted(a["FileName"] for a in by_name.values()
                                                    if a["TensorTypes"] == tensor_map),
            }
        candidates[candidate_id]["assignments"].append(assignments)
    plan = {
        "schema_version": VERSION,
        "campaign_id": spec["campaign_id"],
        "specification": copy.deepcopy(spec),
        "source_manifest_sha256": digest(source),
        "artifact_context_id": digest(spec["artifact_context"]),
        "base_quant": base.get("BaseQuant", "Q8_0"),
        "source_model_id": source.get("SourceModelId"),
        "source_architecture_family": source.get("SourceArchitectureFamily"),
        "dimensions": prepared,
        "factorial_cells": cell_count,
        "unique_maps": len(candidates),
        "candidates": list(candidates.values()),
        "notes": ["Proposals have no inherited quality measurements.",
                  "Map equality is not artifact-content equality; verify emitted GGUFs.",
                  "Fingerprints are supplied by the operator; this planner does not inspect model weights."],
    }
    plan["plan_id"] = digest(plan)
    return plan


def validate_plan(plan):
    require(plan.get("schema_version") == VERSION, "Unsupported plan version")
    content = {k: v for k, v in plan.items() if k != "plan_id"}
    require(plan.get("plan_id") == digest(content), "Plan changed after freezing; generate a new campaign plan")
    validate_protocol(plan["specification"])
    ids = [c["candidate_id"] for c in plan["candidates"]]
    require(len(ids) == len(set(ids)), "Duplicate candidate IDs")
    for candidate in plan["candidates"]:
        require(digest(normalize_map(candidate["tensor_types"])) == candidate["candidate_id"],
                "Candidate identity does not match its exact map")
    return plan


def evaluation_id(plan, partition, fidelity):
    require(partition in PARTITIONS, "Unknown data partition")
    context = dict(plan["specification"]["evaluation_contexts"][partition])
    positive_int(fidelity, "fidelity_tokens", maximum=context["token_budget"])
    require(fidelity == context["token_budget"] or context["sample_policy"] == "nested_prefix",
            "Partial evaluation requires a declared nested_prefix protocol")
    context["token_budget"] = fidelity
    return digest(context)


def clone_manifest(plan, ids=None):
    selected = set(ids) if ids is not None else None
    artifacts = []
    for candidate in plan["candidates"]:
        if selected is not None and candidate["candidate_id"] not in selected:
            continue
        artifacts.append({
            "FileName": candidate["file_name"], "DisplayName": "Experiment " + candidate["candidate_id"][:12],
            "ShortName": "EXP-" + candidate["candidate_id"][:12], "Provider": "MagicQuant experiment",
            "QuantFamily": plan["base_quant"], "BaseQuant": plan["base_quant"], "IsHybrid": True,
            "UsedImatrix": plan["specification"]["artifact_context"]["imatrix_sha256"] is not None,
            "SourceKld": None, "SourcePpl": None, "SourceSizeBytes": None,
            "TensorTypes": candidate["tensor_types"],
        })
    require(selected is None or len(artifacts) == len(selected), "Unknown selected candidate")
    return {"SchemaVersion": 1, "Generator": "MagicQuant discovery_lab", "SourceRepository": None,
            "SourceModelId": plan["source_model_id"], "SourceArchitectureFamily": plan["source_architecture_family"],
            "Notes": f"Unmeasured experimental recipes. Frozen plan {plan['plan_id']}.", "Artifacts": artifacts}


def measurement_template(plan, partition="discovery"):
    fidelity = plan["specification"]["evaluation_contexts"][partition]["token_budget"]
    return [{"schema_version": VERSION, "plan_id": plan["plan_id"],
             "candidate_id": c["candidate_id"], "artifact_context_id": plan["artifact_context_id"],
             "artifact_sha256": None, "evaluation_context_id": evaluation_id(plan, partition, fidelity),
             "partition": partition, "fidelity_tokens": fidelity, "replicate": "0", "status": "pending",
             "size_bytes": None, "kld": None, "build_seconds": 0, "evaluation_seconds": 0,
             "blocks": []} for c in plan["candidates"]]


def load_measurements(plan, path):
    known = {c["candidate_id"] for c in plan["candidates"]}
    rows, keys, artifacts, block_partitions = [], set(), {}, {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = parse_json(line)
            prefix = f"measurement line {line_no}"
            require(row.get("schema_version") == VERSION and row.get("plan_id") == plan["plan_id"],
                    f"{prefix}: wrong schema or campaign plan")
            cid, partition, fidelity = row.get("candidate_id"), row.get("partition"), row.get("fidelity_tokens")
            require(cid in known, f"{prefix}: unknown candidate")
            require(row.get("artifact_context_id") == plan["artifact_context_id"], f"{prefix}: wrong artifact context")
            require(row.get("evaluation_context_id") == evaluation_id(plan, partition, fidelity),
                    f"{prefix}: wrong evaluation identity or fidelity")
            require(isinstance(row.get("replicate", "0"), str), "replicate must be a string")
            key = cid, partition, fidelity, row.get("replicate", "0")
            require(key not in keys, f"{prefix}: duplicate measurement; assign explicit replicate IDs")
            keys.add(key)
            status = row.get("status")
            require(status in ("pending", "measured", "build_failed", "evaluation_failed"), f"{prefix}: unknown status")
            for cost in ("build_seconds", "evaluation_seconds"):
                number(row.get(cost, 0), cost)
            if status == "measured":
                number(row.get("kld"), "kld")
                positive_int(row.get("size_bytes"), "size_bytes")
                sha(row.get("artifact_sha256"), "artifact_sha256")
                signature = row["artifact_sha256"], row["size_bytes"]
                require(cid not in artifacts or artifacts[cid] == signature,
                        f"{prefix}: same recipe yielded different artifacts; use a separate campaign")
                artifacts[cid] = signature
                block_ids = set()
                for block in row.get("blocks", []):
                    require(isinstance(block.get("id"), str) and block["id"] and block["id"] not in block_ids,
                            "Block IDs must be unique content/chunk identities")
                    block_ids.add(block["id"])
                    require(block["id"] not in block_partitions or block_partitions[block["id"]] == partition,
                            f"{prefix}: block identity reused across data partitions")
                    block_partitions[block["id"]] = partition
                    positive_int(block.get("tokens"), "block tokens")
                    number(block.get("kld_sum"), "block kld_sum")
                if row.get("blocks"):
                    block_tokens = sum(b["tokens"] for b in row["blocks"])
                    require(block_tokens <= fidelity,
                            "Block token counts exceed evaluation fidelity")
                    if block_tokens == fidelity:
                        block_mean = sum(b["kld_sum"] for b in row["blocks"]) / block_tokens
                        require(math.isclose(block_mean, row["kld"], rel_tol=1e-9, abs_tol=1e-12),
                                "Full-coverage block KLD disagrees with the recorded scalar")
            else:
                require(row.get("kld") is None, f"{prefix}: a process failure/pending run cannot have a quality label")
                require(not row.get("blocks"), f"{prefix}: non-measurements cannot supply quality blocks")
            rows.append(row)
    return rows


def measurements_at(plan, rows, partition, fidelity=None):
    fidelity = fidelity or plan["specification"]["evaluation_contexts"][partition]["token_budget"]
    grouped = defaultdict(list)
    for row in rows:
        if row["partition"] == partition and row["fidelity_tokens"] == fidelity and row["status"] == "measured":
            grouped[row["candidate_id"]].append(row)
    return {cid: {"candidate_id": cid, "kld": statistics.mean(x["kld"] for x in group),
                  "size_bytes": group[0]["size_bytes"], "replicates": len(group),
                  "evaluation_seconds": sum(x.get("evaluation_seconds", 0) for x in group),
                  "build_seconds": sum(x.get("build_seconds", 0) for x in group)}
            for cid, group in grouped.items()}


def frontier(points):
    groups = defaultdict(list)
    for point in points:
        groups[point["size_bytes"]].append(point)
    best, result = math.inf, []
    for size in sorted(groups):
        minimum = min(x["kld"] for x in groups[size])
        if minimum < best:
            result.extend(sorted((x for x in groups[size] if x["kld"] == minimum), key=lambda x: x["candidate_id"]))
            best = minimum
    return result


def best_under(points, ceilings):
    points = list(points)
    return [{"byte_ceiling": cap, "best": min((p for p in points if p["size_bytes"] <= cap),
                                              key=lambda p: (p["kld"], p["size_bytes"], p["candidate_id"]),
                                              default=None)} for cap in sorted(set(ceilings))]


def interactions(plan, measured):
    dimensions = plan["dimensions"]
    names = [d["name"] for d in dimensions]
    cell_map = {tuple(a[n] for n in names): c["candidate_id"]
                for c in plan["candidates"] for a in c["assignments"]}
    results, missing = [], 0
    for i, j in itertools.combinations(range(len(dimensions)), 2):
        others = [k for k in range(len(dimensions)) if k not in (i, j)]
        for context in itertools.product(*(dimensions[k]["states"] for k in others)):
            base_cell = [d["states"][0]["name"] for d in dimensions]
            for k, state in zip(others, context):
                base_cell[k] = state["name"]
            for si, sj in itertools.product(dimensions[i]["states"][1:], dimensions[j]["states"][1:]):
                cells = []
                for ai, aj in ((False, False), (True, False), (False, True), (True, True)):
                    cell = list(base_cell)
                    if ai: cell[i] = si["name"]
                    if aj: cell[j] = sj["name"]
                    cells.append(cell_map[tuple(cell)])
                if not all(cid in measured for cid in cells):
                    missing += 1
                    continue
                values = [measured[cid]["kld"] for cid in cells]
                results.append({"dimensions": [names[i], names[j]], "states": [si["name"], sj["name"]],
                                "context": {names[k]: base_cell[k] for k in others},
                                "cells_00_10_01_11": cells, "kld_00_10_01_11": values,
                                "interaction_kld": values[3] - values[1] - values[2] + values[0]})
    return {"complete_contrasts": sorted(results, key=lambda r: (r["interaction_kld"], r["cells_00_10_01_11"])),
            "incomplete_contrasts": missing,
            "interpretation": "Negative contrast means less damage than the sum of these two local moves; it is not a universal group interaction or a significance test."}


def analyze(plan, rows, partition):
    measured = measurements_at(plan, rows, partition)
    return {"schema_version": VERSION, "plan_id": plan["plan_id"], "partition": partition,
            "coverage": {"planned_unique_maps": len(plan["candidates"]), "fully_measured_maps": len(measured),
                         "missing_candidate_ids": sorted({c["candidate_id"] for c in plan["candidates"]} - set(measured)),
                         "status_counts": {status: sum(r["partition"] == partition and r["status"] == status for r in rows)
                                           for status in ("pending", "measured", "build_failed", "evaluation_failed")}},
            "full_measured_frontier": frontier(measured.values()),
            "best_under_byte_ceilings": best_under(measured.values(), plan["specification"]["byte_ceilings"]),
            "interactions": interactions(plan, measured),
            "scope": "Only compatible observations at full declared fidelity; no spacing or release curation."}


def load_scores(plan, document):
    require(document.get("plan_id") == plan["plan_id"], "Score plan identity mismatch")
    expected = evaluation_id(plan, "discovery", plan["specification"]["evaluation_contexts"]["discovery"]["token_budget"])
    require(document.get("training_evaluation_context_id") == expected,
            "Score training context must be the declared discovery context")
    known = {c["candidate_id"] for c in plan["candidates"]}
    training = document.get("training_candidate_ids", [])
    require(isinstance(training, list) and len(training) == len(set(training)) and set(training) <= known,
            "Declare unique known training_candidate_ids")
    scores = {}
    for row in document.get("scores", []):
        cid = row.get("candidate_id")
        require(cid in known and cid not in scores, "Score candidate missing, unknown, or duplicated")
        require(type(row.get("eligible")) is bool, "Each score must declare eligibility")
        if row["eligible"]:
            positive_int(row.get("predicted_size_bytes"), "predicted_size_bytes")
            number(row.get("raw_kld"), "raw_kld")
            number(row.get("projected_kld"), "projected_kld")
        else:
            require(bool(row.get("exclusion_reason")), "Ineligible rows need an exclusion_reason")
        scores[cid] = row
    return scores, set(training)


def features(plan):
    dimensions = plan["dimensions"]
    terms = [(d["name"], s["name"]) for d in dimensions for s in d["states"][1:]]
    # A regularized first-order residual is deliberately small. Pair effects are
    # measured separately; this does not fit an unconstrained pair matrix.
    require(len(terms) <= 128, "Residual model exceeds the bounded feature budget")
    return {c["candidate_id"]: [1.0] + [float(c["assignments"][0][name] == state) for name, state in terms]
            for c in plan["candidates"]}


def solve(matrix, vector):
    augmented = [list(row) + [value] for row, value in zip(matrix, vector)]
    n = len(vector)
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        require(abs(augmented[pivot][column]) > 1e-15, "Singular residual fit; increase regularization")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [v / scale for v in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            scale = augmented[row][column]
            augmented[row] = [v - scale * p for v, p in zip(augmented[row], augmented[column])]
    return [row[-1] for row in augmented]


def residual_predictions(feature_map, acquired, scores, regularization):
    number(regularization, "regularization", minimum=1e-12)
    known = [cid for cid in sorted(acquired) if cid in scores and scores[cid]["eligible"]]
    if not known:
        return {cid: row["raw_kld"] for cid, row in scores.items() if row["eligible"]}
    n = len(next(iter(feature_map.values())))
    matrix = [[0.0] * n for _ in range(n)]
    vector = [0.0] * n
    for cid in known:
        x = feature_map[cid]
        y = acquired[cid]["kld"] - scores[cid]["raw_kld"]
        for i in range(n):
            vector[i] += x[i] * y
            for j in range(n):
                matrix[i][j] += x[i] * x[j]
    for i in range(n): matrix[i][i] += regularization
    weights = solve(matrix, vector)
    return {cid: max(0.0, row["raw_kld"] + sum(a * b for a, b in zip(feature_map[cid], weights)))
            for cid, row in scores.items() if row["eligible"]}


def rank_batch(plan, scores, excluded, policy, count, *, acquired=None, seed=0, regularization=0.001):
    require(policy in ("projected", "raw", "disagreement", "random", "sequential_residual"), "Unknown policy")
    pool = [cid for cid, row in scores.items() if row["eligible"] and cid not in excluded]
    rng = random.Random(seed)
    # Keep one seeded permutation of the frozen population. Re-drawing the same
    # RNG prefix over a shrinking pool makes later choices depend on hash order
    # and batch size instead of merely removing already requested candidates.
    random_rank = {cid: rng.random() for cid in sorted(c["candidate_id"] for c in plan["candidates"])}
    residual = residual_predictions(features(plan), acquired or {}, scores, regularization) if policy == "sequential_residual" else {}
    def priority(cid):
        row = scores[cid]
        value = {"projected": row["projected_kld"], "raw": row["raw_kld"],
                 "disagreement": -abs(row["raw_kld"] - row["projected_kld"]),
                 "random": random_rank[cid], "sequential_residual": residual.get(cid, row["raw_kld"])}[policy]
        return value, row["predicted_size_bytes"], cid
    ordered = sorted(pool, key=priority)
    caps = sorted(set(plan["specification"]["byte_ceilings"]))
    selected = []
    while len(selected) < count:
        before = len(selected)
        for cap in caps:
            cid = next((c for c in ordered if c not in selected and scores[c]["predicted_size_bytes"] <= cap), None)
            if cid is not None:
                selected.append(cid)
                if len(selected) == count: break
        if len(selected) == before: break
    return selected


def replay(plan, rows, score_document, *, budget, batch_size=3, seed=0, regularization=0.001):
    positive_int(budget, "budget", maximum=MAX_RECIPES)
    positive_int(batch_size, "batch_size", maximum=budget)
    scores, training = load_scores(plan, score_document)
    discovery = measurements_at(plan, rows, "discovery")
    validation = measurements_at(plan, rows, "validation")
    require(training <= set(discovery), "Initial training labels must have valid full-fidelity discovery measurements")
    caps = plan["specification"]["byte_ceilings"]
    oracle = best_under(validation.values(), caps)
    results = []
    for policy in ("projected", "raw", "disagreement", "random", "sequential_residual"):
        acquired = {cid: discovery[cid] for cid in training}
        selected, trace = [], []
        while len(selected) < budget:
            batch = rank_batch(plan, scores, training | set(selected), policy, min(batch_size, budget - len(selected)),
                               acquired=acquired, seed=seed, regularization=regularization)
            if not batch: break
            labels_before = sorted(acquired)
            selected.extend(batch)
            # A proposed candidate's discovery outcome is revealed only AFTER selection.
            # Validation and holdout observations are never used to select or fit.
            for cid in batch:
                if cid in discovery: acquired[cid] = discovery[cid]
            trace.append({"batch": len(trace) + 1, "available_labels_before": labels_before,
                          "requested_candidate_ids": batch,
                          "new_valid_discovery_labels": [cid for cid in batch if cid in discovery]})
        # A request that failed or has no discovery result consumes budget but
        # cannot earn a winner through a validation label from another run.
        available = set(acquired)
        visible = [validation[cid] for cid in sorted(available) if cid in validation]
        achieved = best_under(visible, caps)
        regrets = [{"byte_ceiling": actual["byte_ceiling"],
                    "kld_regret_to_observed_oracle": (actual["best"]["kld"] - ideal["best"]["kld"])
                    if actual["best"] is not None and ideal["best"] is not None else None}
                   for actual, ideal in zip(achieved, oracle)]
        oracle_frontier = {p["candidate_id"] for p in frontier(validation.values())}
        costs = [r for r in rows if r["partition"] == "discovery" and r["candidate_id"] in selected
                 and r["status"] != "pending"]
        results.append({"policy": policy, "requested_new_recipes": len(selected), "trace": trace,
                        "selected_candidate_ids": selected, "best_under_byte_ceilings": achieved,
                        "successful_new_discovery_recipes": len(set(selected) & available),
                        "validation_eligible_candidate_ids": sorted(available),
                        "regret": regrets, "observed_frontier_recall": len(available & oracle_frontier) / len(oracle_frontier)
                        if oracle_frontier else None,
                        "requests_without_full_discovery_label": sorted(set(selected) - set(discovery)),
                        "requests_without_validation_label": sorted(set(selected) - set(validation)),
                        "recorded_build_seconds": sum(r.get("build_seconds", 0) for r in costs),
                        "recorded_evaluation_seconds": sum(r.get("evaluation_seconds", 0) for r in costs)})
    return {"schema_version": VERSION, "plan_id": plan["plan_id"], "seed": seed, "budget": budget,
            "batch_size": batch_size, "regularization": regularization,
            "score_document_sha256": digest(score_document), "initial_training_candidate_ids": sorted(training),
            "exclusions": [{"candidate_id": c["candidate_id"], "reason": "missing_score" if c["candidate_id"] not in scores
                            else scores[c["candidate_id"]].get("exclusion_reason", "eligible")}
                           for c in plan["candidates"] if c["candidate_id"] not in scores or not scores[c["candidate_id"]]["eligible"]],
            "known_validation_maps": len(validation), "planned_maps": len(plan["candidates"]), "policies": results,
            "scope": "Observed-pool replay with declared frozen external scores, not the full production selector. Missing/rejected maps remain visible. Costs are recorded logical requests, not a matched-compute experiment. External score training provenance must be independently audited."}


def screening(plan, rows, partition, low_tokens, keep_fraction):
    require(0 < keep_fraction <= 1, "keep_fraction must be in (0,1]")
    context = plan["specification"]["evaluation_contexts"][partition]
    positive_int(low_tokens, "low_tokens", maximum=context["token_budget"] - 1)
    require(context["sample_policy"] == "nested_prefix" and low_tokens < context["token_budget"],
            "Screening needs a shorter declared nested-prefix fidelity")
    low, full = measurements_at(plan, rows, partition, low_tokens), measurements_at(plan, rows, partition)
    common = set(low) & set(full)
    # Size strata prevent a global low-KLD screen from discarding the low-byte frontier.
    caps = sorted(set(plan["specification"]["byte_ceilings"]))
    retained = set()
    for cap in caps:
        eligible = sorted((cid for cid in low if low[cid]["size_bytes"] <= cap), key=lambda cid: (low[cid]["kld"], cid))
        retained.update(eligible[:math.ceil(len(eligible) * keep_fraction)])
    full_frontier = {p["candidate_id"] for p in frontier(full.values())}
    return {"schema_version": VERSION, "plan_id": plan["plan_id"], "partition": partition,
            "low_tokens": low_tokens, "keep_fraction": keep_fraction,
            "common_maps": len(common), "full_maps": len(full), "low_maps": len(low),
            "retained_candidate_ids": sorted(retained),
            "frontier_recall": len(retained & full_frontier) / len(full_frontier) if full_frontier else None,
            "dropped_frontier_candidate_ids": sorted(full_frontier - retained),
            "frontier_without_low_fidelity": sorted(full_frontier - set(low)),
            "scope": "Retrospective screening audit; overlapping size strata can retain more than keep_fraction globally. No inferred wall-time speedup."}


def paired_comparison(plan, rows, left, right, partition, *, replicate="0", resamples=2000, seed=0):
    require(left != right, "Choose different candidates")
    positive_int(resamples, "resamples", maximum=100000)
    full = plan["specification"]["evaluation_contexts"][partition]["token_budget"]
    selected_rows = {}
    def pick(cid):
        selected = [r for r in rows if r["candidate_id"] == cid and r["partition"] == partition
                    and r["fidelity_tokens"] == full and r.get("replicate", "0") == replicate and r["status"] == "measured"]
        require(len(selected) == 1 and selected[0].get("blocks"), "Both candidates need one measured replicate with block data")
        selected_rows[cid] = selected[0]
        return {b["id"]: b for b in selected[0]["blocks"]}
    a, b = pick(left), pick(right)
    require(set(a) == set(b), "Paired comparison requires identical block identities, without silently dropping blocks")
    require(all(a[k]["tokens"] == b[k]["tokens"] for k in a), "Paired block token counts differ")
    blocks = [(b[k]["kld_sum"] - a[k]["kld_sum"], a[k]["tokens"]) for k in sorted(a)]
    block_tokens = sum(x[1] for x in blocks)
    require(block_tokens <= full, "Block token counts exceed evaluation fidelity")
    complete_coverage = block_tokens == full
    if complete_coverage:
        for cid, supplied in ((left, a), (right, b)):
            require(math.isclose(sum(x["kld_sum"] for x in supplied.values()) / block_tokens,
                                 selected_rows[cid]["kld"], rel_tol=1e-9, abs_tol=1e-12),
                    "Full-coverage block KLD disagrees with the recorded scalar")
    def average(sample):
        return sum(x[0] for x in sample) / sum(x[1] for x in sample)
    interval = None
    if len(blocks) >= 2:
        rng = random.Random(seed)
        bootstrap = sorted(average(rng.choices(blocks, k=len(blocks))) for _ in range(resamples))
        interval = [bootstrap[int((resamples - 1) * .025)], bootstrap[int((resamples - 1) * .975)]]
    return {"schema_version": VERSION, "plan_id": plan["plan_id"], "partition": partition,
            "left": left, "right": right, "right_minus_left_kld": average(blocks),
            "right_minus_left_block_kld": average(blocks),
            "right_minus_left_scalar_kld": selected_rows[right]["kld"] - selected_rows[left]["kld"],
            "contrast_scope": "full_evaluation" if complete_coverage else "supplied_blocks_only",
            "block_coverage_fraction": block_tokens / full,
            "paired_block_bootstrap_interval_95": interval, "blocks": len(blocks),
            "block_tokens": block_tokens, "evaluation_tokens": full,
            "resamples": resamples, "seed": seed,
            "scope": "The contrast and interval describe only the supplied independent blocks; partial coverage does not establish the full scalar difference. The scalar difference is reported separately without an interval. Negative difference favors right. One block cannot estimate sampling uncertainty; this is not hardware uncertainty or a universal task-quality guarantee."}


def restoration_stage(plan, stage, rows, budget, ceiling, min_gain, prior=None):
    """Select one bounded batch from a frozen factorial using only paid-for observations."""
    positive_int(budget, "budget", maximum=MAX_RECIPES)
    positive_int(ceiling, "ceiling")
    number(min_gain, "min_gain")
    dims = plan["dimensions"]
    defaults = {d["name"]: d["states"][0]["name"] for d in dims}
    moves = {}
    for candidate in plan["candidates"]:
        choices = [frozenset((name, state) for name, state in assignment.items() if state != defaults[name])
                   for assignment in candidate["assignments"]]
        moves[candidate["candidate_id"]] = min(choices, key=lambda choice: (len(choice), sorted(choice)))
    incumbent = next(cid for cid, move in moves.items() if not move)
    decisions = {"plan_id": plan["plan_id"], "stage": stage, "ceiling_bytes": ceiling,
                 "min_kld_gain": min_gain, "request_budget": budget, "incumbent_id": incumbent}
    if stage == "smoke":
        state_order = {(d["name"], state["name"]): (state_index, dim_index)
                       for dim_index, d in enumerate(dims)
                       for state_index, state in enumerate(d["states"])}
        selected = sorted((cid for cid, move in moves.items() if len(move) == 1),
                          key=lambda cid: state_order[next(iter(moves[cid]))])[:budget]
    else:
        expected = "smoke" if stage == "confirm" else "confirm"
        require(prior and prior.get("stage") == expected and prior.get("plan_id") == plan["plan_id"],
                f"{stage} requires the prior {expected} decision for this plan")
        require(prior.get("ceiling_bytes") == ceiling and prior.get("min_kld_gain") == min_gain,
                "Restoration decision settings changed between stages")
        allowed = set(prior["candidate_ids"])
        require(incumbent in allowed and allowed <= moves.keys(), "Prior decision has invalid candidate IDs")
        measured = measurements_at(plan, rows, "discovery" if stage == "confirm" else "validation")
        decisions["prior_decision_sha256"] = digest(prior)
        decisions["missing_or_failed_prior_ids"] = sorted(allowed - measured.keys())
        base = measured.get(incumbent)
        favorable = sorted(
            (cid for cid in allowed - {incumbent} if base and cid in measured
             and measured[cid]["size_bytes"] <= ceiling
             and base["kld"] - measured[cid]["kld"] > min_gain),
            key=lambda cid: (measured[cid]["kld"], measured[cid]["size_bytes"], cid))
        decisions["favorable_prior_ids"] = favorable
        if stage == "confirm":
            selected = favorable[:budget]
        else:
            ranked_pairs = []
            for cid, move in moves.items():
                if len(move) != 2 or cid in allowed:
                    continue
                anchors = [rank for rank, seed in enumerate(favorable) if moves[seed] < move]
                if anchors:
                    ranked_pairs.append((-len(anchors), anchors[0], cid))
            selected = [cid for _, _, cid in sorted(ranked_pairs)[:budget]]
    decisions["candidate_ids"] = ([incumbent] if stage != "expand" else []) + selected
    decisions["stop"] = not selected
    return decisions


def archive_ceilings(archive, ceilings):
    rows = archive.get("measurements")
    require(archive.get("schemaVersion") == VERSION and isinstance(rows, list),
            "Expected a version 1 measured-frontier archive")
    for row in rows:
        positive_int(row["observation"]["sizeBytes"], "observed bytes")
        number(row["observation"]["kld"], "observed KLD")
    views = {"all_measured": rows}
    for name, flag in (("policy_frontier", "onUnspacedFrontier"), ("pre_spacing", "inPreSpacingSelection"),
                       ("curated_selection", "inCuratedSelection")):
        views[name] = [row for row in rows if row[flag]] if all(flag in row for row in rows) else None
    results = []
    for cap in sorted(set(ceilings)):
        positive_int(cap, "ceiling")
        record = {"ceiling_bytes": cap}
        for name, members in views.items():
            eligible = [row for row in members if row["observation"]["sizeBytes"] <= cap] if members is not None else None
            record[name] = {"available": members is not None,
                            "best": min(eligible, key=lambda row: (row["observation"]["kld"],
                                                                  row["observation"]["sizeBytes"],
                                                                  row["observation"]["key"])) if eligible else None}
        results.append(record)
    return {"archive_sha256": digest(archive), "schema_version": VERSION, "ceilings": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="Freeze a bounded exact-map factorial and clone manifest")
    p.add_argument("--source-manifest", required=True); p.add_argument("--spec", required=True); p.add_argument("--output", required=True)
    p = sub.add_parser("restore", help="Stage a bounded smoke, confirmation, or expansion clone manifest")
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stage", choices=("smoke", "confirm", "expand"), required=True)
    p.add_argument("--budget", type=int, required=True, help="Maximum added recipes, beyond the incumbent")
    p.add_argument("--ceiling-bytes", type=int, required=True)
    p.add_argument("--min-kld-gain", type=float, required=True)
    p.add_argument("--measurements")
    p.add_argument("--prior-decision")
    p = sub.add_parser("archive-ceilings", help="Query measured and curated winners under hard byte limits")
    p.add_argument("--archive", required=True)
    p.add_argument("--ceiling-bytes", type=int, nargs="+", required=True)
    p.add_argument("--output", required=True)
    for command in ("analyze", "replay", "screen", "paired", "propose"):
        p = sub.add_parser(command)
        p.add_argument("--plan", required=True); p.add_argument("--output", required=True)
        if command != "propose": p.add_argument("--measurements", required=True)
        if command in ("analyze", "screen", "paired"):
            p.add_argument("--partition", choices=PARTITIONS, required=True)
        if command in ("replay", "propose"):
            p.add_argument("--scores", required=True); p.add_argument("--budget", type=int, required=True)
            p.add_argument("--seed", type=int, default=0)
        if command == "replay":
            p.add_argument("--batch-size", type=int, default=3); p.add_argument("--regularization", type=float, default=.001)
        if command == "propose": p.add_argument("--policy", choices=("projected", "raw", "disagreement", "random"), required=True)
        if command == "screen":
            p.add_argument("--low-tokens", type=int, required=True); p.add_argument("--keep-fraction", type=float, default=.5)
        if command == "paired":
            p.add_argument("--left", required=True); p.add_argument("--right", required=True)
            p.add_argument("--replicate", default="0"); p.add_argument("--resamples", type=int, default=2000); p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        output = Path(args.output)
        require(not output.exists(), f"Output already exists: {output}; use a new path to preserve evidence")
        if args.command == "archive-ceilings":
            result = archive_ceilings(read_json(args.archive), args.ceiling_bytes)
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(output, result)
            return 0
        if args.command == "plan":
            plan = plan_experiment(read_json(args.source_manifest), read_json(args.spec))
            output.mkdir(parents=True)
            write_json(output / "plan.json", plan)
            write_json(output / "magicquant.clone-configs.json", clone_manifest(plan))
            (output / "measurements.template.jsonl").write_text("".join(canonical(r) + "\n" for r in measurement_template(plan)), encoding="utf-8")
            print(f"{plan['factorial_cells']} cells, {plan['unique_maps']} unique exact maps; plan {plan['plan_id']}")
            return 0
        plan = validate_plan(read_json(args.plan))
        if args.command == "restore":
            require(args.stage == "smoke" or (args.measurements and args.prior_decision),
                    "Confirmation and expansion require compatible measurements and the prior decision")
            rows = load_measurements(plan, args.measurements) if args.stage != "smoke" else []
            prior = read_json(args.prior_decision) if args.stage != "smoke" else None
            decision = restoration_stage(plan, args.stage, rows, args.budget,
                                         args.ceiling_bytes, args.min_kld_gain, prior)
            output.mkdir(parents=True)
            write_json(output / "restoration-decision.json", decision)
            if not decision["stop"]:
                write_json(output / "magicquant.clone-configs.json", clone_manifest(plan, decision["candidate_ids"]))
            print(output)
            return 0
        if args.command == "propose":
            positive_int(args.budget, "budget", maximum=MAX_RECIPES)
            document = read_json(args.scores)
            scores, training = load_scores(plan, document)
            ids = rank_batch(plan, scores, training, args.policy, args.budget, seed=args.seed)
            output.mkdir(parents=True)
            write_json(output / "magicquant.clone-configs.json", clone_manifest(plan, ids))
            write_json(output / "proposal.json", {"schema_version": VERSION, "plan_id": plan["plan_id"],
                       "policy": args.policy, "seed": args.seed, "budget": args.budget,
                       "score_document_sha256": digest(document), "selected_candidate_ids": ids,
                       "scope": "No measurement file was loaded during proposal selection."})
            return 0
        rows = load_measurements(plan, args.measurements)
        if args.command == "analyze": result = analyze(plan, rows, args.partition)
        elif args.command == "replay": result = replay(plan, rows, read_json(args.scores), budget=args.budget,
                                                       batch_size=args.batch_size, seed=args.seed, regularization=args.regularization)
        elif args.command == "screen": result = screening(plan, rows, args.partition, args.low_tokens, args.keep_fraction)
        else: result = paired_comparison(plan, rows, args.left, args.right, args.partition,
                                         replicate=args.replicate, resamples=args.resamples, seed=args.seed)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, result)
        print(output)
        return 0
    except (ProtocolError, ValueError, KeyError, TypeError, OSError) as exc:
        print(f"discovery_lab: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
