# Discovery search: runtime controls and evidence

This page describes the implemented selection changes. The search still uses learned tensor recipes, measured General KLD, and model bytes. These changes make specific candidates reachable and retain evidence; they do not establish a new model-quality frontier without a real campaign.

## Defaults and opt-in behavior

| Behavior | Default |
| --- | --- |
| Apply the deterministic near-anchor gain requirement before SQL `LIMIT` | Always enabled |
| Count the complete deterministically eligible query pool | Always enabled |
| Reconcile compatible measured contextual references and probes | Always enabled |
| Write the measured archive and unspaced frontier | Always enabled |
| Extend the last ordinary interior window to its larger anchor | Disabled |
| Build contextual swaps from isolated size/KLD rescue evidence | Disabled |

A custom configuration that omits the new keys inherits the same opt-in defaults as the distributed YAML.

```yaml
isolation_pruning:
  kld_size_rescue_enabled: false
  kld_size_rescue_max_candidates_per_group: 1
  kld_size_rescue_max_context_probes_per_run: 3

candidate_selection:
  interior_window_fractions: [0.35, 0.35]
  complete_interior_coverage: false
```

The production projection and anomaly scoring policy are unchanged by these controls. The optional prediction-score export and offline experiment tools are documented in [the discovery lab](discovery-lab.md).

## Candidate filtering before truncation

Near-baseline and interior queries already require a candidate to beat their prediction-space linear KLD line and fit the intersection of prediction and real-validation size windows. They also impose a stronger gain requirement close to the smaller prediction anchor.

Previously, the query fetched a limited ranked prefix before applying that last requirement. Every fetched row could fail while a later row passed. The query now applies the near-anchor requirement before ordering and limiting results. SQL and in-memory diagnostics share `NearAnchorGainRequirement`.

The requirement retains the existing semantics:

- Outside the configured near-anchor zone, the additional gain threshold does not apply.
- Inside or exactly on the zone boundary, predicted gain must be at least the configured fraction of the anchors' KLD gap, bounded below by the improvement epsilon.
- A zero prediction-anchor size span bypasses this additional requirement. The ordinary line-improvement condition remains separate.

`DeterministicEligibleCount` now counts the complete eligible pool. `FetchedCandidateCount` and the scan limit still describe the bounded prefix fetched for diversity/validation. Rejection counts are pool counts; they are not inferred from that prefix.

This correction does not increase the configured physical validation-attempt limits. A window that previously returned no usable candidate can now use its existing allowance.

Implementation: [RemainingCombinationStore.cs](../src/MagicQuant/Services/RemainingCombinationStore.cs), [SelectionEligibility.cs](../src/MagicQuant/Services/SelectionEligibility.cs), and [PredictionGuidedHybridSelectionService.cs](../src/MagicQuant/Services/PredictionGuidedHybridSelectionService.cs).

## Optional complete interior coverage

With the default fractions `[0.35, 0.35]` and `complete_interior_coverage: false`, ordinary interior discovery covers the first 35% and the next 35% of an adjacent-anchor size interval.

With `complete_interior_coverage: true`, its final window ends at the larger anchor:

| Window | Default | Complete coverage |
| --- | --- | --- |
| First | 0–35% | 0–35% |
| Last | 35–70% | 35–100% |

The number of windows and configured attempts per window remain the same. The extension is applied in both prediction-space and real-validation coordinates; candidates must still satisfy their intersected window and the existing gain conditions.

This setting changes ordinary interior discovery only. Strict replacement, near-baseline replacement, and the existing smart fallback retain their policies. Smart interior fallback already extends its final window and remains a separate failure-triggered path.

Equal attempt limits are not an equal-compute guarantee. Previously empty windows may now produce requests, model sizes differ, and cache hits can differ. Record requested recipes, physical builds, evaluator work, and elapsed time separately when comparing campaigns.

## Bounded isolated size/KLD rescue

The rescue path retains evidence from group candidates removed by the existing bad-trade heuristic. It does not change that heuristic's arithmetic or remove global candidate bans.

### What enters the queue

The isolation optimizer considers a retained bad-trade removal only if it is still banned after the normal group processing. Candidates already removed before that stage by hard-damage or other filtering do not enter through this queue.

A queued candidate must have valid finite metrics, be no larger and no worse in KLD than the recorded accepted anchor, and improve size or improve KLD beyond the configured floating-point epsilon. Another measured group candidate must not dominate it under the same size/KLD comparison.

The queue preserves the original removal reason, group and baseline identities, and both sides' isolated bytes/KLD. Queue recording can occur while contextual testing is disabled.

| Setting | Default | Normalized range | Meaning |
| --- | --- | --- | --- |
| `kld_size_rescue_enabled` | `false` | Boolean | Permit the additional local test batch |
| `kld_size_rescue_max_candidates_per_group` | `1` | 0–16 | Bound retained states per group |
| `kld_size_rescue_max_context_probes_per_run` | `3` | 0–128 | Bound planned local recipe requests |

Zero candidates per group leaves the queue empty. Zero contextual probes prevents the additional batch even when rescue is enabled.

### How a contextual request is constructed

Rescue runs after ordinary strict, near, and interior selection and after measured contextual reconciliation. It uses the resulting measured incumbents.

For each queued state, the planner visits the lowest-size, highest-size, middle, then remaining incumbent contexts. The group must be active, and the incumbent's effective group choice—explicit or inherited from its carrier—must equal the exact accepted-anchor baseline from the isolated comparison.

Only that group's learned recipe is replaced. The carrier and other group assignments are copied from the incumbent. Duplicate configuration requests and already-present incumbent configurations are excluded. The batch stops at the run cap.

The planner deduplicates configuration keys; this is not a claim that different recipe labels always produce different tensor bytes. Keep the builder's effective-map/artifact checks and count actual work separately.

The requested swaps go through real construction/benchmarking and current-evidence checks. Valid measurements enter final size/KLD consideration and the archive. A favorable isolated observation alone never becomes a measured hybrid score.

**Neither queue recording nor contextual testing unbans a Cartesian group choice.** This is a bounded route for specific measured comparisons, not a general reopening of rejected states.

Implementation: [IsolationOptimizationService.cs](../src/MagicQuant/Services/IsolationOptimizationService.cs) and [IsolationRescuePlanner.cs](../src/MagicQuant/Services/IsolationRescuePlanner.cs).

## Reconcile both sides of measured contextual probes

Final reconciliation previously admitted one best confirmed beneficial probe. It now examines both reference and probe configurations from the current scoped contextual observations.

The observation must match architecture family, tensor-group profile, model, imatrix, and General category, and must be explicitly contextual, not an old BF16 isolation, with all active groups explicit. Each side must resolve to a compatible current benchmark snapshot. Its recorded configuration key, when present, must match; its recorded KLD must agree with the snapshot within the implemented numeric tolerance: the greater of `1e-12` absolute and `1e-9 * abs(recorded KLD)`.

`Accepted` and beneficial/harmful classification describe the hypothesis. They no longer decide whether either already-measured artifact deserves frontier consideration. A better reference from a harmful probe can therefore be considered without globally unbanning the reference's isolated group state.

Current snapshot loading enforces benchmark evidence compatibility. Missing legacy proof, mismatched inputs, invalid metrics, or observation disagreement cannot be replaced by the observation's stored scalar alone. Reconciliation records why a side was omitted.

Reconciliation can use compatible historical contextual measurements even when new anomaly generation is disabled. The legacy best-beneficial reconciliation summary remains available when anomaly mode is enabled; the new archive contains the broader reconciliation record.

Implementation: [MeasuredFrontierArchive.cs](../src/MagicQuant/Services/MeasuredFrontierArchive.cs) and the selector's `LoadContextualMeasurementsAsync`.

## Archive and curated release are separate views

The selector returns:

| Result | Contents |
| --- | --- |
| `MeasuredSnapshots` | Current compatible General measurements, plus valid measurements encountered by the current selection phases |
| `UnspacedFrontier` | The existing final dominance/equivalent-truth result over those measurements, without release spacing |
| `Survivors` | The curated selector result after its normal gates, contextual reconciliation, optional rescue, spacing, and final dominance |

The archive can include pure/native or isolation artifacts, dominated observations, and valid candidates that failed a selector line gate. A failed process with no valid current measurement supplies no quality observation. Within a configuration key, the archive keeps the last supplied current observation rather than selecting the most optimistic repeated scalar.

“Unspaced” retains the existing final judge: same-or-smaller bytes and strictly lower KLD using the configured epsilon, plus the existing equivalent-truth representative selection. It does not introduce a different mathematical Pareto definition. All valid measurement rows remain available even when that policy removes a frontier representative.

Archiving a row does not enable its release or export every artifact. Normal failed-line candidates are retained for research without automatically entering the curated selector. Contextual references/probes and opted-in rescue results follow the reconciliation described above. Existing manual release enablement and export remain downstream.

### Location

With an output directory, the file is:

```text
<output-directory>/magicquant-manifest/magicquant.measured-frontier.json
```

Without an output directory, it is written in the selector's GGUF diagnostics directory: the model MagicQuant directory's `GGUF` subdirectory, then the shared MagicQuant directory's `GGUF` subdirectory, then `./GGUF` as fallback.

### Schema version 1

The JSON contains:

- `schemaVersion`, `generatedAtUtc`, `modelId`, `imatrixIdentity`, and `comparisonPolicy`.
- `measuredCount`, `unspacedFrontierCount`, `preSpacingCount`, and `curatedCount`.
- `measurements`: each entry contains `observation`, `slots`, `onUnspacedFrontier`, `inPreSpacingSelection`, `inCuratedSelection`, and `recordedEliminations`.
- `contextualReconciliation`: observation ID, side (`reference` or `probe`), configuration key, recorded KLD, and resolution status.
- `isolatedRescueEnabled`, `isolatedRescueQueue`, and `isolatedRescueAttempts`.

An `observation` includes its configuration key, display/provider/family metadata, bytes, KLD, PPL, and `evidenceIdentityHash`. `slots` stores the carrier and nine encoded group choices. `inPreSpacingSelection` records membership after measurement reconciliation and immediately before release spacing. Each recorded elimination identifies its reason and the winner's configuration key, measured bytes, and KLD. A measured recipe may have no recorded elimination if it was never admitted to release selection. Reconciliation statuses are `included`, `missing_configuration`, `observation_configuration_mismatch`, `current_measurement_unavailable_or_incompatible`, and `observation_kld_mismatch`.

A rescue attempt records the candidate configuration, incumbent context key, isolation evidence, whether a valid current measurement was available, and its result when available. These entries describe requests and outcomes; they do not assert that the request produced a fresh physical build.

Keep the associated benchmark evidence envelopes, configuration, exact-map exports, and run provenance. Runtime numeric recipe IDs are not a cross-campaign identity, and an evidence hash is not the full proof object. The archive alone is not an automatically validated input to an unrelated campaign.

## Acceptance checks before relying on model results

The CPU regression suite exercises the query false-empty case with 126 distinct configurations, SQL/in-memory boundary agreement, opt-in window coverage, rescue scope/caps, harmful-reference reconciliation, incompatible-evidence rejection, and close unspaced options:

```sh
dotnet test tests/MagicQuant.Tests/MagicQuant.Tests.csproj -c Release --filter FullyQualifiedName~SearchDiscoveryCorrectnessTests
```

A representative hardware campaign should then establish the following:

1. **Freeze the comparison.** Pin source weights, learned maps, imatrix or explicit imatrix-off, toolchain, corpus/reference, context, and execution settings. Decide whether deterministic fixes are shared by both experimental arms. Keep independent validation/holdout inputs separate.
2. **Check default behavior first.** With the two opt-in flags disabled, verify that no rescue batch runs, the existing ordinary window fractions remain, and SQL diagnostics separate full eligible counts from fetched counts. Verify that compatible current measurements appear in the archive and incompatible evidence stays excluded.
3. **Check one opt-in change at a time.** For coverage, verify the final ordinary window reaches its larger anchor without adding windows. For rescue, start with the three-request cap and inspect every changed group against its recorded anchor state. Global runtime bans and the generated Cartesian universe should remain unchanged by rescue.
4. **Verify paid-for outcomes.** Check emitted tensor maps and artifact/evaluation identities, actual bytes, and real General results. Confirm that a valid contextual reference reaches final consideration even when its hypothesis is harmful or rejected. Dominated results may still be excluded from the frontier.
5. **Inspect both output views.** A close useful point may appear on the unspaced frontier but not in the curated selection. Failed selector gates should not erase a valid measurement from the archive. Preserve negative and unsuccessful requests.
6. **Judge quality on independent data.** Compare credible finalists with their incumbents on the same independent chunks and predefined byte ceilings. Record request counts, physical builds, evaluator work, and elapsed time separately. A new prediction, changed shortlist, or larger archive is not a measured quality gain.

These runtime controls provide an auditable experiment path. They do not run the complete offline factorial, refit the general predictor after every result, or establish global saturation.

## Resource-aware discovery for a fixed component

Under a common exact payload, ordering by model size, absolute differences, and full-span spacing are invariant to subtracting its constant size. Percentage savings, size premiums, and absolute footprint ceilings need the chosen denominator or axis. Record total serialized bytes separately so release size and disk planning retain their original meaning. Model-weight estimates and live VRAM require additional placement and runtime evidence.

The qualified rehearsal preserves component-excluded measured sizes and builds a frontier from compatible receipts. Full pipeline pruning, prediction, and production selection still need the resource axis wired through their normalized candidates. [Detailed methodology](../wiki/qualified-components.md).

Interpret the component-excluded objective as a serialized size axis. Removing a constant payload preserves pairwise byte savings, but changes percentage denominators and does not predict device placement, context state, or scratch peaks.

Qualified rehearsal replay also reports a size-only near-anchor check for each measured peer. It compares the total-size ceiling with the ceiling obtained by applying the configured growth percentage to verified component-excluded bytes and then adding the fixed payload back. Both ceilings use serialized coordinates for straightforward comparison with measured files. The percentage is part of derived replay identity. This diagnostic uses measured peers and does not change the live prediction store or run candidate selection.

The replay also applies the production KLD-only bad-trade predicate to both footprints for each comparable measured peer. It records the damage multiplier in the derived context. This exposes when the denominator alone changes a KLD-only decision. Group-level pruning also evaluates perplexity and contextual eligibility. The replay does not recreate those inputs or apply a live ban.

Survivor spacing uses a fraction of the measured frontier's byte span. A single verified, fixed payload cancels from both the span and each neighbor gap. Qualified rehearsal replay now runs the same spacing implementation on total and component-excluded byte coordinates and records both survivor identity lists. A regression exercises an actual spacing collapse and confirms the lists agree. This invariance depends on a common excluded payload across the cohort.

For a live search with a verified source-preserved component excluded from the objective, prediction-space anomaly screening uses the remaining bytes of the comparison twin as the denominator for relative savings and smoke scores. The predicted GGUF sizes and absolute savings still report serialized bytes.
