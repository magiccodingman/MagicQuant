"""Behavioral experiments for the offline lab; these use synthetic data, never model scores."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import discovery_lab as lab


def fixture(dimensions=3, states=3):
    names = ["blk.0.attn_q.weight", "blk.0.ffn_down.weight", "output.weight"]
    artifacts = []
    for name, kind in (("base.gguf", "Q8_0"), ("small.gguf", "Q4_K"), ("middle.gguf", "Q6_K")):
        artifacts.append({"FileName": name, "BaseQuant": "Q8_0", "SourceKld": 99,
                          "TensorTypes": {**{n: kind for n in names}, "blk.0.norm.weight": "F32"}})
    source = {"SchemaVersion": 1, "Artifacts": artifacts, "SourceModelId": "synthetic-fixture"}
    spec = {
        "schema_version": 1, "campaign_id": "synthetic-fixture", "base_artifact": "base.gguf",
        "max_recipes": 27, "byte_ceilings": [160, 240, 310],
        "artifact_context": {"source_weights_sha256": lab.digest("source"),
                             "quantizer_sha256": lab.digest("quantizer"), "imatrix_sha256": None,
                             "quantizer_options": {}},
        "evaluation_contexts": {
            p: {"chunks_sha256": lab.digest(p), "tokenizer_sha256": lab.digest("tokenizer"),
                "reference_sha256": lab.digest("reference-" + p), "evaluator_sha256": lab.digest("evaluator"),
                "context_length": 2048, "token_budget": 8192, "sample_policy": "nested_prefix",
                "numerical_topology": "synthetic-no-device"} for p in lab.PARTITIONS},
        "dimensions": [{"name": f"group-{i}", "tensor_patterns": [names[i]],
                        "states": [{"name": label, "donor_artifact": donor}
                                   for label, donor in (("base", "$base"), ("small", "small.gguf"),
                                                        ("middle", "middle.gguf"))][:states]}
                       for i in range(dimensions)]}
    return source, spec


def synthetic_rows(plan):
    rows = []
    for partition in lab.PARTITIONS:
        for row, candidate in zip(lab.measurement_template(plan, partition), plan["candidates"]):
            a = candidate["assignments"][0]
            changes = sum(state != "base" for state in a.values())
            small = sum(state == "small" for state in a.values())
            row.update(status="measured", artifact_sha256=lab.digest("artifact-" + candidate["candidate_id"]),
                       size_bytes=300 - changes * 30 - small * 20,
                       kld=.001 + changes * .001 + small * .0003,
                       build_seconds=2, evaluation_seconds=5)
            rows.append(row)
    return rows


def score_document(plan, rows):
    observed = lab.measurements_at(plan, rows, "discovery")
    first = plan["candidates"][0]["candidate_id"]
    return {"plan_id": plan["plan_id"], "training_evaluation_context_id": lab.evaluation_id(plan, "discovery", 8192),
            "training_candidate_ids": [first],
            "scores": [{"candidate_id": cid, "eligible": True, "predicted_size_bytes": point["size_bytes"],
                        "raw_kld": point["kld"] * 1.1, "projected_kld": point["kld"] * 1.2}
                       for cid, point in observed.items()]}


class DiscoveryLabTests(unittest.TestCase):
    def setUp(self):
        self.source, self.spec = fixture()
        self.plan = lab.plan_experiment(self.source, self.spec)

    def test_restoration_expands_only_after_requested_candidate_confirms(self):
        rows = synthetic_rows(self.plan)
        smoke = lab.restoration_stage(self.plan, "smoke", [], 2, 300, .0001)
        incumbent, selected, other = smoke["candidate_ids"]
        for row in rows:
            if row["candidate_id"] in (selected, other) and row["partition"] == "discovery":
                row["kld"] = .0005
            if row["candidate_id"] == other and row["partition"] == "discovery":
                row["size_bytes"] = 301
            if row["candidate_id"] == selected and row["partition"] == "holdout":
                row["kld"] = 0
        confirm = lab.restoration_stage(self.plan, "confirm", rows, 2, 300, .0001, smoke)
        self.assertEqual(confirm["candidate_ids"], [incumbent, selected])
        blocked = lab.restoration_stage(self.plan, "expand", rows, 2, 300, .0001, confirm)
        self.assertTrue(blocked["stop"])
        for row in rows:
            if row["candidate_id"] == selected and row["partition"] == "validation":
                row["kld"] = .0005
        expanded = lab.restoration_stage(self.plan, "expand", rows, 2, 300, .0001, confirm)
        self.assertFalse(expanded["stop"])
        self.assertEqual(len(set(expanded["candidate_ids"])), 2)
        self.assertFalse(set(expanded["candidate_ids"]) & set(smoke["candidate_ids"]))
        with self.assertRaises(lab.ProtocolError):
            lab.restoration_stage(self.plan, "expand", rows, 2, 299, .0001, confirm)

    def test_archive_caps_keep_unpublished_measurements_and_legacy_schema(self):
        measured = {"observation": {"key": "a", "sizeBytes": 99, "kld": .10},
                    "onUnspacedFrontier": True, "inCuratedSelection": False}
        published = {"observation": {"key": "b", "sizeBytes": 101, "kld": .09},
                     "onUnspacedFrontier": True, "inCuratedSelection": True}
        result = lab.archive_ceilings({"schemaVersion": 1, "measurements": [measured, published]}, [100, 101])
        tight, loose = result["ceilings"]
        self.assertEqual(tight["all_measured"]["best"], measured)
        self.assertIsNone(tight["curated_selection"]["best"])
        self.assertFalse(tight["pre_spacing"]["available"])
        self.assertEqual(loose["curated_selection"]["best"], published)

    def load(self, rows, plan=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return lab.load_measurements(plan or self.plan, path)

    def test_factorial_exact_maps_preserve_protected_and_unselected_tensors(self):
        self.assertEqual(27, self.plan["factorial_cells"])
        self.assertEqual(27, self.plan["unique_maps"])
        self.assertEqual(self.plan, lab.plan_experiment(self.source, self.spec))
        for candidate in self.plan["candidates"]:
            self.assertEqual("F32", candidate["tensor_types"]["blk.0.norm.weight"])
            self.assertEqual(candidate["candidate_id"], lab.digest(candidate["tensor_types"]))
        clone = lab.clone_manifest(self.plan)
        self.assertTrue(all(a["SourceKld"] is None and a["SourceSizeBytes"] is None for a in clone["Artifacts"]))

    def test_random_priority_is_stable_across_batches_and_exclusions(self):
        # All recipes fit every ceiling, isolating random priority from the
        # intentionally separate round-robin allocation among size ceilings.
        scores = {c["candidate_id"]: {"eligible": True, "predicted_size_bytes": 1,
                                      "raw_kld": .01, "projected_kld": .01}
                  for c in self.plan["candidates"]}
        for seed in (0, 17, 101):
            whole = lab.rank_batch(self.plan, scores, set(), "random", len(scores), seed=seed)
            initially_excluded = {whole[0], whole[4]}
            expected = [cid for cid in whole if cid not in initially_excluded]
            for batch_size in (1, 2, 3, 7, len(scores)):
                with self.subTest(seed=seed, batch_size=batch_size):
                    selected = []
                    while len(selected) < len(expected):
                        batch = lab.rank_batch(self.plan, scores, initially_excluded | set(selected),
                                               "random", min(batch_size, len(expected) - len(selected)),
                                               seed=seed)
                        self.assertTrue(batch)
                        selected.extend(batch)
                    self.assertEqual(expected, selected)

    def test_duplicate_effective_maps_keep_design_aliases(self):
        source, spec = fixture(1, 3)
        source["Artifacts"][2]["TensorTypes"] = dict(source["Artifacts"][0]["TensorTypes"])
        plan = lab.plan_experiment(source, spec)
        self.assertEqual(3, plan["factorial_cells"])
        self.assertEqual(2, plan["unique_maps"])
        self.assertEqual(2, len(plan["candidates"][0]["assignments"]))

    def test_plan_mutation_does_not_silently_change_an_experiment(self):
        lab.validate_plan(self.plan)
        changed = copy.deepcopy(self.plan)
        changed["specification"]["byte_ceilings"] = [123]
        with self.assertRaisesRegex(lab.ProtocolError, "changed after freezing"):
            lab.validate_plan(changed)

    def test_excessive_factorial_fails_before_output(self):
        self.spec["max_recipes"] = 26
        with self.assertRaisesRegex(lab.ProtocolError, "27 cells"):
            lab.plan_experiment(self.source, self.spec)

    def test_overlapping_empty_and_protected_groups_are_rejected(self):
        for patterns in (["output.weight"], ["missing.*"]):
            spec = copy.deepcopy(self.spec)
            spec["dimensions"][0]["tensor_patterns"] = patterns
            with self.assertRaises(lab.ProtocolError): lab.plan_experiment(self.source, spec)
        source, spec = fixture(1, 2)
        source["Artifacts"][1]["TensorTypes"]["blk.0.norm.weight"] = "F16"
        spec["dimensions"][0]["tensor_patterns"] = ["blk.0.norm.weight"]
        with self.assertRaisesRegex(lab.ProtocolError, "protected"):
            lab.plan_experiment(source, spec)

    def test_partition_labels_cannot_hide_reused_data(self):
        self.spec["evaluation_contexts"]["holdout"]["chunks_sha256"] = self.spec["evaluation_contexts"]["validation"]["chunks_sha256"]
        with self.assertRaisesRegex(lab.ProtocolError, "distinct chunk"):
            lab.plan_experiment(self.source, self.spec)

    def test_actual_identity_fidelity_and_finite_quality_are_required(self):
        original = synthetic_rows(self.plan)[0]
        for change in ({"evaluation_context_id": "wrong"}, {"artifact_context_id": "wrong"},
                       {"fidelity_tokens": 32768}, {"artifact_sha256": "unverified"},
                       {"kld": float("nan")}, {"size_bytes": 0}):
            with self.subTest(change=change), self.assertRaises(lab.ProtocolError):
                self.load([dict(original, **change)])

    def test_failures_are_not_negative_quality_labels(self):
        row = synthetic_rows(self.plan)[0]
        row["status"] = "build_failed"
        with self.assertRaisesRegex(lab.ProtocolError, "cannot have a quality label"):
            self.load([row])
        row["kld"] = None
        loaded = self.load([row])
        result = lab.analyze(self.plan, loaded, "discovery")
        self.assertEqual(0, result["coverage"]["fully_measured_maps"])
        self.assertEqual(1, result["coverage"]["status_counts"]["build_failed"])

    def test_duplicate_replicates_and_different_artifacts_are_rejected(self):
        row = synthetic_rows(self.plan)[0]
        with self.assertRaisesRegex(lab.ProtocolError, "duplicate measurement"):
            self.load([row, row])
        second = dict(row, replicate="1", artifact_sha256=lab.digest("changed-bytes"))
        with self.assertRaisesRegex(lab.ProtocolError, "different artifacts"):
            self.load([row, second])

    def test_full_fidelity_and_partial_fidelity_remain_separate(self):
        row = synthetic_rows(self.plan)[0]
        low = dict(row, fidelity_tokens=2048, evaluation_context_id=lab.evaluation_id(self.plan, "discovery", 2048))
        loaded = self.load([low])
        self.assertFalse(lab.measurements_at(self.plan, loaded, "discovery"))
        self.assertEqual(1, len(lab.measurements_at(self.plan, loaded, "discovery", 2048)))

    def test_contextual_interaction_uses_all_four_measured_cells(self):
        plan = lab.plan_experiment(*fixture(2, 2))
        rows = [r for r in synthetic_rows(plan) if r["partition"] == "validation"]
        for row, kld in zip(rows, (.010, .030, .020, .025)): row["kld"] = kld
        measured = lab.measurements_at(plan, self.load(rows, plan), "validation")
        result = lab.interactions(plan, measured)
        self.assertEqual(1, len(result["complete_contrasts"]))
        self.assertAlmostEqual(-.015, result["complete_contrasts"][0]["interaction_kld"])
        measured.pop(rows[-1]["candidate_id"])
        self.assertEqual(1, lab.interactions(plan, measured)["incomplete_contrasts"])

    def test_frontier_keeps_close_points_and_equal_metric_aliases(self):
        points = [{"candidate_id": name, "size_bytes": size, "kld": kld}
                  for name, size, kld in (("a", 100, .1), ("b", 101, .09), ("c", 200, .01),
                                          ("alias", 101, .09), ("dominated", 150, .11))]
        self.assertEqual({"a", "b", "c", "alias"}, {p["candidate_id"] for p in lab.frontier(points)})

    def test_replay_does_not_use_validation_or_holdout_labels_to_select(self):
        rows = self.load(synthetic_rows(self.plan))
        scores = score_document(self.plan, rows)
        first = lab.replay(self.plan, rows, scores, budget=6, batch_size=2)
        changed = [dict(r, kld=1000-r["kld"]) if r["partition"] != "discovery" else r for r in rows]
        second = lab.replay(self.plan, changed, scores, budget=6, batch_size=2)
        self.assertEqual([p["trace"] for p in first["policies"]], [p["trace"] for p in second["policies"]])
        for policy in first["policies"]:
            acquired = set(scores["training_candidate_ids"])
            for batch in policy["trace"]:
                self.assertEqual(acquired, set(batch["available_labels_before"]))
                self.assertFalse(acquired.intersection(batch["requested_candidate_ids"]))
                acquired.update(batch["new_valid_discovery_labels"])

    def test_missing_scores_and_unmeasured_requests_remain_visible(self):
        rows = synthetic_rows(self.plan)
        scores = score_document(self.plan, rows)
        scores["scores"].pop()
        initial = scores["training_candidate_ids"][0]
        limited = [r for r in rows if r["partition"] != "discovery" or r["candidate_id"] == initial]
        result = lab.replay(self.plan, limited, scores, budget=3)
        self.assertEqual("missing_score", result["exclusions"][0]["reason"])
        self.assertTrue(all(p["requests_without_full_discovery_label"] for p in result["policies"]))

    def test_failed_or_unobserved_discovery_request_cannot_earn_validation_credit(self):
        plan = lab.plan_experiment(*fixture(1, 2))
        original = synthetic_rows(plan)
        scores = score_document(plan, original)
        initial = scores["training_candidate_ids"][0]
        requested = next(c["candidate_id"] for c in plan["candidates"] if c["candidate_id"] != initial)
        for status in ("build_failed", "evaluation_failed", None):
            rows = [copy.deepcopy(r) for r in original
                    if r["partition"] != "discovery" or r["candidate_id"] == initial]
            for row in rows:
                if row["partition"] == "validation":
                    row["kld"] = .5 if row["candidate_id"] == initial else .01
            if status:
                failed = next(copy.deepcopy(r) for r in original
                              if r["partition"] == "discovery" and r["candidate_id"] == requested)
                failed.update(status=status, kld=None)
                rows.append(failed)
            result = lab.replay(plan, self.load(rows, plan), scores, budget=1, batch_size=1)
            for policy in result["policies"]:
                self.assertEqual([requested], policy["selected_candidate_ids"])
                self.assertEqual(1, policy["requested_new_recipes"])
                self.assertEqual(0, policy["successful_new_discovery_recipes"])
                self.assertEqual([initial], policy["validation_eligible_candidate_ids"])
                self.assertEqual(0, policy["observed_frontier_recall"])
                best = next(x["best"] for x in policy["best_under_byte_ceilings"] if x["byte_ceiling"] == 310)
                self.assertEqual(initial, best["candidate_id"])

    def test_heldout_context_cannot_be_declared_score_training_context(self):
        rows = synthetic_rows(self.plan)
        scores = score_document(self.plan, rows)
        scores["training_evaluation_context_id"] = lab.evaluation_id(self.plan, "holdout", 8192)
        with self.assertRaisesRegex(lab.ProtocolError, "discovery context"):
            lab.load_scores(self.plan, scores)

    def test_residual_fit_updates_only_acquired_finite_labels(self):
        feature_map = {"a": [1, 0], "b": [1, 1], "c": [1, 2]}
        scores = {cid: {"eligible": True, "raw_kld": .01} for cid in feature_map}
        result = lab.residual_predictions(feature_map, {"a": {"kld": .01}, "b": {"kld": .02}}, scores, 1e-8)
        self.assertAlmostEqual(.03, result["c"], places=7)
        self.assertEqual(.01, lab.residual_predictions(feature_map, {}, scores, .001)["c"])

    def test_screening_counts_final_winners_missing_from_short_run(self):
        rows = synthetic_rows(self.plan)
        baseline = rows[0]
        low = dict(baseline, fidelity_tokens=2048, evaluation_context_id=lab.evaluation_id(self.plan, "discovery", 2048))
        result = lab.screening(self.plan, rows + [low], "discovery", 2048, .5)
        self.assertTrue(result["frontier_without_low_fidelity"])
        self.assertLess(result["frontier_recall"], 1)

    def test_paired_block_comparison_matches_identity_and_weights_tokens(self):
        rows = [r for r in synthetic_rows(self.plan) if r["partition"] == "validation"][:2]
        rows[0]["blocks"] = [{"id": "doc-a", "tokens": 100, "kld_sum": 1},
                              {"id": "doc-b", "tokens": 300, "kld_sum": 3}]
        rows[1]["blocks"] = [{"id": "doc-a", "tokens": 100, "kld_sum": .5},
                              {"id": "doc-b", "tokens": 300, "kld_sum": 1.5}]
        rows = self.load(rows)
        a, b = [r["candidate_id"] for r in rows]
        result = lab.paired_comparison(self.plan, rows, a, b, "validation", resamples=100)
        self.assertAlmostEqual(-.005, result["right_minus_left_kld"])
        self.assertEqual([-.005, -.005], result["paired_block_bootstrap_interval_95"])
        rows[1]["blocks"][0]["id"] = "different-document"
        with self.assertRaisesRegex(lab.ProtocolError, "identical block"):
            lab.paired_comparison(self.plan, rows, a, b, "validation")

    def test_one_block_does_not_produce_false_precision(self):
        rows = [r for r in synthetic_rows(self.plan) if r["partition"] == "validation"][:2]
        for r in rows: r["blocks"] = [{"id": "one", "tokens": 100, "kld_sum": 1}]
        result = lab.paired_comparison(self.plan, rows, rows[0]["candidate_id"], rows[1]["candidate_id"], "validation")
        self.assertIsNone(result["paired_block_bootstrap_interval_95"])

    def test_partial_paired_blocks_are_not_presented_as_the_whole_evaluation_difference(self):
        rows = [r for r in synthetic_rows(self.plan) if r["partition"] == "validation"][:2]
        rows[0]["blocks"] = [{"id": "document", "tokens": 100, "kld_sum": 2}]
        rows[1]["blocks"] = [{"id": "document", "tokens": 100, "kld_sum": 1}]
        result = lab.paired_comparison(self.plan, self.load(rows),
                                      rows[0]["candidate_id"], rows[1]["candidate_id"], "validation")
        self.assertEqual("supplied_blocks_only", result["contrast_scope"])
        self.assertAlmostEqual(100 / 8192, result["block_coverage_fraction"])
        self.assertAlmostEqual(-.01, result["right_minus_left_block_kld"])
        self.assertGreater(result["right_minus_left_scalar_kld"], 0)

    def test_full_coverage_blocks_must_agree_with_scalar_measurement(self):
        row = synthetic_rows(self.plan)[0]
        row["blocks"] = [{"id": "all-evaluated-tokens", "tokens": 8192, "kld_sum": row["kld"] * 8192}]
        self.load([row])
        row["blocks"][0]["kld_sum"] *= 2
        with self.assertRaisesRegex(lab.ProtocolError, "Full-coverage block KLD"):
            self.load([row])

    def test_observed_block_overlap_across_partitions_is_rejected(self):
        rows = synthetic_rows(self.plan)
        selected = [next(r for r in rows if r["partition"] == partition)
                    for partition in ("discovery", "holdout")]
        for row in selected:
            row["blocks"] = [{"id": "same-content-block", "tokens": 100, "kld_sum": .1}]
        with self.assertRaisesRegex(lab.ProtocolError, "reused across data partitions"):
            self.load(selected)

    def test_screening_rejects_zero_or_negative_fidelity(self):
        for low_tokens in (0, -1):
            with self.assertRaisesRegex(lab.ProtocolError, "positive integer"):
                lab.screening(self.plan, synthetic_rows(self.plan), "discovery", low_tokens, .5)

    def test_cli_generates_usable_clone_manifest_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lab.write_json(root / "source.json", self.source); lab.write_json(root / "spec.json", self.spec)
            args = ["plan", "--source-manifest", str(root / "source.json"), "--spec", str(root / "spec.json"), "--output", str(root / "plan")]
            self.assertEqual(0, lab.main(args))
            written = lab.validate_plan(lab.read_json(root / "plan/plan.json"))
            self.assertEqual(self.plan, written)
            self.assertEqual(27, len(lab.read_json(root / "plan/magicquant.clone-configs.json")["Artifacts"]))
            self.assertEqual(27, len(lab.load_measurements(written, root / "plan/measurements.template.jsonl")))
            self.assertEqual(2, lab.main(args))

    def test_json_rejects_duplicate_identity_fields(self):
        with self.assertRaisesRegex(lab.ProtocolError, "Duplicate JSON key"):
            lab.parse_json('{"artifact_context_id":"a","artifact_context_id":"b"}')


if __name__ == "__main__":
    unittest.main()
