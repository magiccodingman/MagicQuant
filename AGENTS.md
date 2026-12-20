# Maintaining MagicQuant

Read [the research index](docs/research/README.md), the relevant mechanism record, and the linked implementation before changing research-sensitive code. Recover the evidence and rationale before retiring or substantially changing a mechanism.

Update user documentation when commands, defaults, or production behavior change. Update the research records when a mechanism, hypothesis, or experiment changes. Preserve meaningful negative and inconclusive results, cross-regime trade-offs, activation and stopping rules, and unanswered historical questions. A single small model provides a compatibility and research case. Generalization requires additional evidence.

When changing behavior, search for superseded claims in the README, CLI help, configuration examples, wiki, generated model cards and contributor guides. Follow the links a first-time reader would use. Distinguish defaults from optional diagnostics and development history. Link performance claims to a measured workload with its cache conditions and comparison scope.

Keep the public research record focused on questions, methods, findings and limitations. Put assignment messages, scheduling instructions and private workspace labels in project communications. Preserve device roles, experimental constraints and reproducible parameters when they affect interpretation.

Keep earlier records identifiable by revision and cite them from new findings. Maintain the research index and cross-references. Record actual byte counts, measurement identity, budgets, costs, controls, and reproduction instructions using the [research record template](docs/research/record-template.md). Separate measurements, documented history, owner reports, and inferences. Keep model weights, restricted inputs, credentials, raw private logs, and workstation-specific paths out of the public repository.

When running conditional discovery, preserve its activation and stopping decisions, failed and duplicate requests, and the provenance of reused measurements. Keep construction identity, evaluation compatibility, and run timing distinguishable. Record the workload order and which resources or artifacts were reused when comparing schedulers.

## Permanent production engineering requirements

- Separate physical scientific observations, construction and mapping knowledge, derived decisions, and presentation. Invalidate only changed dependencies. Reuse measurements when source, effective payload, execution, reference, corpus and other measurement inputs remain compatible. Recompute changed predictions, eligibility and ranks. Measure changed groups or candidates only where effective configurations require it. Names and presentation never require builds or scores.
- Every new receipt, fingerprint, cache, manifest, metadata or evidence contract must handle existing campaigns. Seek compatible historical proof before expensive preparation. Recover or migrate established facts. A missing new record or cache miss alone cannot justify reconstruction. Identify missing facts and minimum necessary work. Never fabricate evidence, accept corruption or reuse incompatible results.
- Obtain explicit owner authorization **before** adding mandatory production qualification or scientific verification, reassurance benchmarks or validation rebuilds, substantial additional CPU/GPU/network/storage work, wider historical invalidation, expensive compatibility requirements without recovery, unrelated architectural scope, or artificial resource limits, execution ceilings or blockers. Report the issue, evidence, solution, compute and storage costs, alternatives and consequences of deferral first.
- Keep expensive experiments in explicit opt-in research workflows unless authorized. Ordinary cheap identity checks, necessary integrity checks and genuinely new authorized campaign work remain permitted.
- Implementation reports must disclose material changes to physical builds, GPU scores, disk reads and writes, downloads, cache compatibility, historical reuse, startup and production stages. Count cumulative CPU and storage work even when encoding and GPU counts are zero. Separate measurements from estimates.
- Prepare independent writable databases against stable, read-only inventory paths. Never churn hard links for workspace preparation. Preserve verifiable source identities and rollback evidence.

See [evidence recovery](docs/research/evidence-recovery.md) for the production audit and recovery examples.
