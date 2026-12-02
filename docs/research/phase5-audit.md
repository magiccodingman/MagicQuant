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
