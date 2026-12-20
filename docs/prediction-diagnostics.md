# Prediction diagnostics and frozen candidate scores

The prediction exports separate three questions: how well the model reconstructs measurements used in fitting, how it scores excluded hybrid outcomes, and which raw interaction signals the production projection suppresses. None of these exports alone proves that a candidate would pass the live selector or improve a measured frontier.

## Reconstruct the measured subset

Run the existing command with the same model, tensor-group profile and imatrix context as the campaign:

```sh
MagicQuant validate-predictions --model-dir /models/example --output-dir /reports/prediction
```

If the campaign uses an imatrix, also pass its `--imatrix-path` or `--imatrix-identity-hash`. The command writes `prediction_validation_general.csv`, `.md` and `.json`. The default JSON mode is `in_sample_reconstruction`: available General outcomes also participate in fitting. It is not an out-of-sample accuracy estimate.

Use an existing campaign directory with its native GGUF, benchmark evidence and original YAML tensor rules. The command resolves the exact model's registered family, selects the existing profile with the matching rule fingerprint, restores persisted custom baseline IDs and derives active groups from the native tensor names. It does not create or activate a tensor-group profile, download external baselines or execute benchmarks. A missing profile or mismatched native tensor signature fails explicitly.

The CSV and JSON keep unscored rows in the coverage denominator. Missing/nonfinite JSON numbers are `null`. Error metrics use only comparable, finite KLD pairs; absent comparisons are `null`, not zero error. Predicted ties earn half credit among pairs with different actual KLD. An entirely tied predictor therefore scores 50% if actual KLD varies. Actual ties are excluded from this accuracy denominator, and a dataset with no orderable actual pairs has no defined accuracy. Kendall tau-b is reported separately and is undefined for an entirely tied axis. These are exact numeric ties, not a claim about measurement uncertainty.

The rank-movement table uses deterministic ranks within the comparable subset and size to break KLD ties. Use the tie-aware pairwise metrics when assessing discrimination; a convenient size tie-break is not additional KLD information.

## Exclude hybrid targets from coefficient fitting

Create a nonempty JSON array of existing configuration keys, copied from the export:

```json
["<existing-hybrid-config-key>", "<another-existing-hybrid-config-key>"]
```

Then run:

```sh
MagicQuant validate-predictions --model-dir /models/example \
  --prediction-holdout-keys /reports/heldout-keys.json \
  --output-dir /reports/coefficient-holdout
```

This produces mode `coefficient_holdout_subset_diagnostic`. The requested configurations and their canonical prediction-coordinate aliases are removed before fitting alpha, beta and the bit-stress threshold. Only the requested measured subset is scored. Targets that are also required pure, base-only or isolation inputs are rejected, because removing them only from coefficient fitting would leave their outcomes inside the features. Unknown keys fail explicitly. The exported fit training keys use canonical prediction coordinates; requested target keys use actual configuration coordinates. `fit_training_config_key_scope` records this distinction, and each scored record provides its canonical key for comparison.

This is a configuration-level coefficient holdout within one existing campaign. Isolation learning remains shared, and arbitrary tensor-map-equivalent configurations are not discovered by this key-based split. For policy development, reserve a separate final audit set and avoid repeatedly using it to choose experiments.

## Inspect raw versus projected signals

Validation JSON has schema version 1. Each record includes:

| Field | Meaning |
|---|---|
| `config_key` | Actual benchmark configuration identity |
| `prediction_config_key` | Synthetic coordinate used to generate features |
| `additive_kld`, `cross_term` | Isolation sum and fitted interaction feature |
| `raw_interaction_kld` | Nonnegative alpha/beta score before PAVA |
| `projected_kld` | Rank-safe PAVA result before anomaly rules |
| `projection_adjustment_kld`, `projection_changed_score` | Direct evidence that projection changed the score |
| `prediction_coverage` | Numeric prediction and size coverage, not live selection eligibility |
| `selection_eligible` | `null`: this diagnostic does not run the selector |
| `actual_kld`, `actual_size_bytes` | Observed outcome, kept separate from prediction |

The metadata records the model/family/profile/imatrix identifiers, fit, training keys, requested holdout keys and a hash of the scored key population. Its `production_replay` value is always `false`.

Quantized pure baselines, including Q8, are scored through their virtual Q8-carrier group coordinates. Their measured KLD is a fit target, not a shortcut input to their own prediction. Native precision remains the zero-damage origin. Real pure artifacts can differ from virtual coordinates on uncovered tensors; the diagnostic states that equivalence is unverified. Removing the former shortcut can change the fitted coefficients and hence production rankings even though the production projection policy is unchanged.

## Export the production materialization population

For an offline challenger experiment, enable the opt-in streaming export:

```yaml
prediction:
  export_candidate_scores: true
```

The normal materializer then writes these files in the model work directory's `PredictionDiagnostics` folder:

- `prediction_candidates_pre_anomaly.jsonl`
- `prediction_candidates_pre_anomaly.metadata.json`

The JSONL is streamed and may be large. Each record carries additive, interaction and projected scores, projected rank, size, anchor flags and prediction coverage. The metadata contains the exact JSONL SHA-256, row counts, fit training keys and context identifiers. Preserve both files together with a timestamped experiment manifest before another materialization replaces them. `prediction_support_score` is the existing heuristic support score, not calibrated uncertainty.

This export captures the actual materialized population at that moment, before anomaly adjustments and selector gates. It does not reinstate states already removed by pruning and does not assert final eligibility. A later materialization or a different population can give a different PAVA score for the same configuration.

The full-population export and the measured-subset diagnostic intentionally describe different scopes. Raw interaction scores can be compared as an offline challenger while the live system continues to use rank-safe projection and existing anomaly behavior. To measure discovery value, join frozen proposal scores to compatible, provenance-checked actual outcomes and evaluate frontier recovery or regret under a fixed budget. Do not fit to the eventual replay targets, and do not interpret reconstruction MAE as frontier improvement.

## Regression coverage

`PredictionDiagnosticTests` exercises misleading all-tie metrics, actual ties, missing coverage, standard JSON nulls, quantized-pure target independence, native zero, coefficient holdout invariance when excluded targets change, rejection of input-feature holdouts, retention of raw scores through the real DuckDB projection path, and the effect of changing the PAVA population. The SQL fixture verifies the same projected scores as C# and the existing size tie-break while preserving the original raw reversal.
