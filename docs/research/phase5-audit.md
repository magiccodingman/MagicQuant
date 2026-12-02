# Phase 5 pre-merge implementation audit

The review starts from the Phase 4 checkpoint `d9afbd4` and the current PR base. The experimental release controls remain separately configurable.

| Area | Inspection and verification | Disposition |
| --- | --- | --- |
| Artifact and evaluation identity | Recipe, native file, calibration, executable, corpora and reference logits enter compatibility checks. Native reference sidecars must match their contents. Treatment of absent artifacts differs for archived measurements and physical replay. | Enabled correctness |
| Live numerical routing | The repository snapshot gate previously reused recorded routing even when the current plan was known. Live reads now check the discovered plan. Offline diagnostics can still inspect their recorded context. The existing execution path continues to require current inputs for a new measurement. | Enabled correctness fix |
| Migration and force-relearning | Phase 4 timing-independent routing changes identity only where legacy evidence needs compatibility re-established. Forced quantization bypasses normal reuse. Stored diagnostic reads remain scoped to the original measurement. | Enabled correctness |
| Discovery and archive | Search bounds and SQL eligibility guard ranking. Conditional search uses explicit attempt caps and checks actual bytes for expansion. Rejected hypotheses with valid General evidence remain observable in the archive. | Enabled archive, optional restoration and rescue |
| Structural search | The exact-map proposal helper protects high-precision tensors, deduplicates exact maps and caps proposals after deterministic byte-delta ranking. The experiment performs build parity and uses actual length for eligibility. | Research-only exact-map experiment |
| Resource ownership | Writer release requires a closed validated artifact while the resident lease controls cleanup and reservations. Fixtures cover partial output, failure, cancellation, repeated disposal and multiple-root fallback. | Recommended opt-in on the measured single-root path |
| Concurrent workloads | Reservation counters are process-local. The campaign qualified one visible GPU, and does not establish cross-process resource accounting or multi-slot numerical parity. | Future qualification |
| Calibration, screening and residual ranking | Preserve independent results and negative controls. No default promotion. | Research |
| Compatibility | Retain control YAML, CLI defaults, package smoke, configuration schema and existing clone and lab paths. | Enabled compatible defaults |

## Reviewed boundaries

- Candidate selection filters eligibility before taking a bounded SQL window. Prediction diagnostics distinguish raw scoring from projected ordering and separate fit rows from forward validation.
- Isolation damage and bad-trade decisions still use the existing thresholds. A near-zero PPL denominator is available as evidence for scoped investigation, with no global floor or implicit reinstatement.
- Restoration requires a measured region, complete learned maps, exact request deduplication and a valid quality measurement before pair expansion. A skipped or failed request is not a quality observation. The shared allowance applies to late rescue and restoration, while ordinary search and earlier anomaly stages keep their own controls.
- The measured archive and curated exports answer different questions. Scientific results remain available even when release spacing makes an older or cheaper artifact the better menu entry.
- The pinned current main branch is `700c5e8eeaff17c3d69bbcbafa9fe0ea9c8d452f`. A merge-tree dry run checks file-level integration without creating a merge commit. The PR remains a draft.

## Independent review follow-up

Startup stale cleanup runs against configured roots in the pipeline, clone, and prediction validation commands. Roots can be shared, and the previous overlap-only owner check let startup cleanup reclaim an ordinary lease whose process was still alive. Cleanup now checks both lease kinds, including legacy single-level directories. An empty model namespace stays in place so cleanup cannot race an acquiring process as it publishes its marker. See [scratch ownership and storage limits](scratch-overlap.md#release-follow-up-artifact-ownership).

The late discovery budget belongs to a single selection run. Selection awaits rescue before starting restoration. Rescue reserves in its planning loop before dispatching the batch. Restoration awaits each stock rebuild, single and pair before considering the next. Batch workers have no reference to the budget. A newly dispatched request consumes one reservation, including a failed build or evaluation. Compatible reuse takes no reservation. Rescue deduplicates configuration keys in planning. Restoration deduplicates resolved construction requests before reserving. Exhausted requests are recorded as withheld and do not dispatch.

The live reuse path computes current execution identity, and the snapshot gate uses the discovered numerical routing outside recorded-context diagnostics. Scratch overlap, restoration, and contextual rescue have separate switches and default off. The existing per-stage caps and optional shared limit remain in force. Structural proposals, calibration, and screening remain research workflows. The [Phase 5 evidence and reconstruction handoff](phase5.md) and [native representation proposal](native-representation.md) retain their existing scope.
