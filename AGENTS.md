# Maintaining MagicQuant

Read [the research index](docs/research/README.md), the relevant mechanism record, and the linked implementation before changing research-sensitive code. Recover the evidence and rationale before retiring or substantially changing a mechanism.

Update user documentation when commands, defaults, or production behavior change. Update the research records when a mechanism, hypothesis, or experiment changes. Preserve meaningful negative and inconclusive results, cross-regime trade-offs, activation and stopping rules, and unanswered historical questions. A single small model provides a compatibility and research case. Generalization requires additional evidence.

Keep earlier records identifiable by revision and cite them from new findings. Maintain the research index and cross-references. Record actual byte counts, measurement identity, budgets, costs, controls, and reproduction instructions using the [research record template](docs/research/record-template.md). Separate measurements, documented history, owner reports, and inferences. Keep model weights, restricted inputs, credentials, raw private logs, and workstation-specific paths out of the public repository.

When running conditional discovery, preserve its activation and stopping decisions, failed and duplicate requests, and the provenance of reused measurements. Keep construction identity, evaluation compatibility, and run timing distinguishable. Record the workload order and which resources or artifacts were reused when comparing schedulers.
