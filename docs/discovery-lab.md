# Bounded discovery experiments

`scripts/discovery_lab.py` turns existing exact tensor maps into bounded, reproducible experiments. It can design a small factorial, emit clone manifests, analyze interactions and the complete measured frontier, compare proposal strategies, audit short evaluations, and compare paired blocks. It uses Python's standard library and does not execute models or download data.

The runtime changes are documented in [discovery search](discovery-search.md), [measurement evidence](measurement-evidence.md), and [prediction diagnostics](prediction-diagnostics.md). The [agent handoff](discovery-handoff.md) gives the order in which to test them on real hardware.

## 1. Freeze the question before measuring

Start from a `magicquant.clone-configs.json` containing actual, compatible tensor maps. Choose an incumbent and a few donors. A dimension selects tensor names using shell-style globs, then substitutes the selected names from a donor. Dimensions must not overlap. Every donor must contain the complete incumbent tensor-name set. Unselected tensors retain the incumbent's assignments; F32 tensors are protected unless explicitly allowed.

For example, three dimensions with three states each create 27 factorial cells. Two dimensions with two states create the four cells needed for one interaction contrast. A dimension can select a group, an early/middle/late block band, an SSM-related family, or a set of expert tensors. This operates on concrete tensor names and does not add new database group IDs or change the production nine-group representation.

The first state of each dimension must preserve the incumbent. The tool checks the product of state counts against `max_recipes` before enumerating it. The default limit is 64, with an explicit hard ceiling of 10,000. Equivalent resulting maps are deduplicated while retaining their design-cell aliases. The budget is therefore visible both as factorial cells and as unique builds.

Create a JSON specification with these fields:

| Field | Required content |
|---|---|
| `schema_version`, `campaign_id` | Version `1` and a descriptive campaign ID |
| `base_artifact` | Exact incumbent `FileName` in the source manifest |
| `max_recipes` | Predeclared cap on factorial cells |
| `byte_ceilings` | Positive integer storage budgets, chosen before inspecting outcomes |
| `artifact_context` | Source-weight SHA-256, quantizer SHA-256, explicit imatrix SHA-256 or `null`, and `quantizer_options` object |
| `evaluation_contexts` | Separate `discovery`, `validation`, and `holdout` definitions |
| `dimensions` | Named dimensions with `tensor_patterns` and named donor states |

Each evaluation context supplies `chunks_sha256`, `tokenizer_sha256`, `reference_sha256`, `evaluator_sha256`, `context_length`, `token_budget`, `sample_policy`, and `numerical_topology`. Digests must identify actual frozen inputs, not descriptive labels. `sample_policy` is `fixed` or `nested_prefix`; only the latter permits shorter fidelities. The three chunk fingerprints must differ. Distinct digests alone cannot prove that two corpora have no overlapping content; verify the split when creating the tokenized chunks.

The [example specification](../examples/discovery-lab/spec.template.json) deliberately contains invalid digest placeholders. Replace them with hashes from the prepared campaign, adjust the artifact names, patterns, and byte ceilings, and save a new specification. The planner validates declarations but does not read source weights or establish that those declarations match a machine's configuration.

```sh
python3 scripts/discovery_lab.py plan \
  --source-manifest /campaign/source/magicquant.clone-configs.json \
  --spec /campaign/design.json --output /campaign/plan-v1
```

This creates `plan.json`, `magicquant.clone-configs.json`, and `measurements.template.jsonl`. `plan_id` hashes the complete frozen plan. `candidate_id` hashes the normalized complete tensor map; it is not a hash of a GGUF. Source scores and source sizes are cleared from generated clone entries so an experimental recipe never inherits a measurement from a donor. All commands refuse to overwrite their requested output path.

## 2. Build and evaluate actual artifacts

Use the generated manifest with the existing clone command and a prepared local configuration:

```sh
magicquant clone-repository-quants --config /campaign/discovery.yaml \
  --source-json /campaign/plan-v1/magicquant.clone-configs.json \
  --benchmark-corpus /campaign/corpora/discovery.txt
```

`--benchmark-corpus` reads an existing nonempty frozen text file directly for General measurements and native reference generation. Keep it outside the export directory, which is reserved for clone outputs. This option does not tokenize, enforce a token count, create nested samples, or reserve a holdout. The default C# corpus budget still uses a character approximation. Exact fidelity experiments need a prepared tokenizer/chunk protocol and a runner that records the actual evaluated tokens. Do not label an approximate character budget as an exact token budget.

Run discovery, validation, and final holdout with separate preserved evaluation directories and matching references. Archive each result before changing context. The current clone command is an artifact builder and benchmark runner, not a three-partition campaign scheduler. Configure reuse deliberately: compatible artifacts may be reused, while changed corpora require fresh reference and candidate measurements.

Clone build reuse requires `clone-artifact-evidence.json`: source, quantizer, imatrix, requested exact map and build-policy identity, plus the current GGUF digest. The evaluator independently checks its measurement envelope. Equal file sizes or an old release summary no longer establish reuse. Resolved clone maps must be read successfully from the generated GGUF; a failed metadata read cannot present the requested map as observed truth.

Clone summaries include `ArtifactSha256`, `EvidenceIdentityHash`, `BuildSeconds`, and `EvaluationSeconds`. These durations describe the current call, including preparation or reuse overhead. A warm reuse is not a new inference-cost observation. Retain the benchmark envelope and native-process logs as well as the summary.

## 3. Record observations without changing the plan

Copy the pending JSONL template to a separate measurement file. Each observation needs:

| Field | Meaning |
|---|---|
| `plan_id`, `candidate_id`, `artifact_context_id` | Identities from the immutable plan |
| `artifact_sha256`, `size_bytes` | Actual measured artifact content and length |
| `evaluation_context_id` | Hash of the declared partition context with the actual fidelity budget |
| `partition`, `fidelity_tokens`, `replicate` | Data split, evaluated token count, and explicit repeat ID |
| `status` | `pending`, `measured`, `build_failed`, or `evaluation_failed` |
| `kld` | Finite nonnegative measured KLD; `null` for every non-measurement |
| `build_seconds`, `evaluation_seconds` | Nonnegative recorded costs, including failed attempts where available |
| `blocks` | Optional independent chunk observations: `id`, `tokens`, and additive `kld_sum` |

`measurement_template(plan, partition)` and `evaluation_id(plan, partition, fidelity)` are importable helpers for an external runner. The template is initially for discovery at full fidelity. There is intentionally no automatic importer that guesses tokenizer, chunk, toolchain, or numerical identities from scalar clone summaries. A runner must verify the actual map, artifact digest, benchmark envelope, and evaluation definition before mapping those observations into this protocol.

All measurements of a candidate in one plan must have identical artifact bytes and size, including across partitions and replicates. A changed build belongs in a new campaign. Duplicate observation keys, nonfinite JSON, duplicate JSON properties, incompatible context IDs, and quality labels attached to failures are rejected. Full-fidelity analysis excludes partial runs. Replicate scalar KLD values are averaged within the same declared context; replicates do not automatically supply an uncertainty estimate.

Use content-derived block IDs consistently across candidates. Reusing an observed block ID in different partitions is rejected. A partition-local label such as `block-1` does not establish provenance. When supplied blocks cover the full token budget, their weighted mean must agree with scalar KLD. Partial coverage remains visible.

## 4. Look for interactions and frontier improvements

```sh
python3 scripts/discovery_lab.py analyze --plan /campaign/plan-v1/plan.json \
  --measurements /campaign/observations.jsonl --partition discovery \
  --output /campaign/analysis-discovery.json
```

The result includes coverage, failures, missing maps, the complete measured Pareto frontier, and the best KLD under each predeclared byte ceiling. This lab uses exact mathematical dominance. The runtime archive uses its established truth-comparison tolerances; these two views should be labeled explicitly when compared. Neither applies release spacing.

For each complete two-by-two contrast, holding every other dimension fixed, the interaction is:

`KLD(11) - KLD(10) - KLD(01) + KLD(00)`.

A negative value means the joint change has less KLD than that local additive comparison predicts. It does not establish a useful size trade until actual artifact sizes are considered. Missing cells produce an incomplete-design record rather than a fabricated contrast. Different background assignments produce different contexts; do not average away a sign reversal before investigating it.

## 5. Compare ways of choosing the next measurements

Prepare a frozen score document with `plan_id`, `training_evaluation_context_id`, `training_candidate_ids`, and `scores`. Each score has a known `candidate_id` and explicit `eligible`. Eligible entries require `predicted_size_bytes`, `raw_kld`, and `projected_kld`; excluded entries require `exclusion_reason`. Copying production exports requires a verified join from actual configuration identity to the exact-map candidate identity. Pure-baseline aliases and arbitrary equivalent maps are not automatically resolved.

Declare every candidate outcome used in producing those scores. The harness checks that declared initial training labels are available in the discovery context, but cannot detect undisclosed training data inside an external producer. Preserve the producer version, training inputs, and raw export with the score file. The production export is before anomaly adjustments and selector gates; it does not establish final eligibility.

```sh
python3 scripts/discovery_lab.py replay --plan /campaign/plan-v1/plan.json \
  --measurements /campaign/observations.jsonl --scores /campaign/frozen-scores.json \
  --budget 12 --batch-size 3 --seed 17 --output /campaign/replay-seed17.json
```

The replay compares projected scores, raw scores, raw/projected disagreement, seeded random selection, and sequential residual correction. The residual challenger fits a regularized first-order one-hot correction to the frozen raw score, using only acquired discovery labels, then refits between batches. It is a small baseline for learning from new measurements, not a Gaussian-process model or calibrated uncertainty estimate. Disagreement is a diagnostic acquisition heuristic, not uncertainty.

Ranking uses predicted sizes and round-robin storage ceilings. Discovery labels are revealed only after a batch is selected. Validation labels score outcomes and never influence selection or fitting; holdout labels are unused. Failed or missing discovery requests consume budget but cannot earn validation credit. Outputs include the full acquisition trace, missing/excluded candidates, observed-oracle regret, measured-frontier recall, and recorded costs.

This is observed-pool replay, not exact production-selector replay. The oracle covers only maps measured on validation. Equal recipe budgets do not imply equal GPU time or byte-write cost. Compare several seeds and report the coverage and costs; retain an untouched final holdout for deciding whether the chosen policy generalizes.

For a forward proposal that cannot read outcome labels at all:

```sh
python3 scripts/discovery_lab.py propose --plan /campaign/plan-v1/plan.json \
  --scores /campaign/frozen-scores.json --budget 3 --policy disagreement \
  --seed 17 --output /campaign/proposal-01
```

The result contains a selected clone manifest and proposal provenance. This command accepts no measurement file. The sequential residual method currently exists in replay; a production sequential coordinator remains follow-up work.

## 6. Test whether shorter evaluations are useful

```sh
python3 scripts/discovery_lab.py screen --plan /campaign/plan-v1/plan.json \
  --measurements /campaign/observations.jsonl --partition discovery \
  --low-tokens 8192 --keep-fraction 0.5 --output /campaign/screen-8192.json
```

The full context must declare a larger budget and `nested_prefix`. The audit compares short and full observations, promotes low-KLD candidates within storage ceilings, and reports full-frontier points lost by screening. A frontier candidate without a short observation counts as missed. The overlapping storage strata can retain more than the requested fraction globally. This is a retrospective recall check; it does not run adaptive promotion or claim a measured speedup. Validate recall and actual evaluation costs before using it to cut real budgets.

## 7. Compare paired uncertainty

```sh
python3 scripts/discovery_lab.py paired --plan /campaign/plan-v1/plan.json \
  --measurements /campaign/observations.jsonl --partition validation \
  --left CANDIDATE_ID_A --right CANDIDATE_ID_B --replicate 0 \
  --resamples 2000 --seed 17 --output /campaign/paired-a-b.json
```

Both candidates need identical block identities and token counts. The tool resamples paired independent blocks and computes the token-weighted right-minus-left KLD difference. Negative favors the right candidate. It reports the block contrast separately from the full scalar contrast, labels partial coverage, and returns no interval for a single block. Choose independent chunk boundaries in the evaluation runner; this routine cannot make adjacent dependent tokens independent or estimate hardware nondeterminism.

Task accuracy, coding behavior, long-context quality, and cross-topology repeatability require separate evaluations. Keep their context IDs and outcomes separate from the distribution-divergence label. The handoff lists those experiments rather than implying that KLD alone answers them.

## Stage conditional restoration

An exact-map plan with an aggressive incumbent can drive a bounded restoration campaign through the existing clone command. Choose donor patches or layer slices that represent the intended precision restores. Keep size and KLD objectives fixed across stages.

```sh
python scripts/discovery_lab.py restore --stage smoke --plan plan.json \
  --output smoke --budget 3 --ceiling-bytes 900000000 --min-kld-gain 0.001
python scripts/discovery_lab.py restore --stage confirm --plan plan.json \
  --measurements discovery.jsonl --prior-decision smoke/restoration-decision.json \
  --output confirm --budget 2 --ceiling-bytes 900000000 --min-kld-gain 0.001
python scripts/discovery_lab.py restore --stage expand --plan plan.json \
  --measurements discovery-and-validation.jsonl --prior-decision confirm/restoration-decision.json \
  --output expand --budget 2 --ceiling-bytes 900000000 --min-kld-gain 0.001
```

Smoke picks distinct single moves across dimensions. Score discovery builds, then use `confirm` to spend validation budget on measured, in-cap improvements. Expansion proposes exact-map pairs containing a confirmed single. The incumbent is a separate control in smoke and confirmation. Failed or absent measurements and out-of-cap recipes cannot turn into confirmed improvements. Pair proposals still require fresh physical evidence and actual byte checks, and the final audit partition does not enter these decisions. A stop decision omits the clone manifest. This policy is experimental and runs alongside the ordinary selector.

## Query hard caps in a measured archive

```sh
python scripts/discovery_lab.py archive-ceilings --archive magicquant.measured-frontier.json \
  --ceiling-bytes 1000000000 1100000000 1200000000 --output cap-results.json
```

The query minimizes measured KLD with actual file sizes. It exposes the best observation in measured, policy-frontier, pre-spacing, and curated views. A missing field in a legacy archive produces an unavailable view. A present view with no eligible rows returns an empty result. Winners retain their measurement identity, selection flags, and recorded elimination links where present.

## Propose bounded structural donor changes

The [research helper](../scripts/structural_proposals.py) ranks exact-map changes by estimated payload bytes. Supply complete incumbent and donor maps for the same tensor universe, a payload estimate for each implicated tensor/type pair, the model's block count, and explicit minimum, maximum, target and request cap. A shared set of known map identities avoids proposing the same complete assignment twice. It considers each matching tensor family and its early, middle and late bands, retaining protected high-precision assignments.

Use the exact-map builder and confirm the produced tensor assignments. The produced file length decides hard-ceiling eligibility. These proposals are a research input. Ordinary pipeline configurations retain their existing controls. See the [Phase 5 campaign](research/phase5.md) for measured stopping decisions and held-out comparisons.
