# MagicQuant: methods and research

MagicQuant is a benchmark-driven GGUF evaluation and mixed-precision discovery system. This wiki explains why its search and measurement mechanisms exist, how to interpret their results, and where their assumptions break down.

If you are new to quantization or just want to run MagicQuant, start with the [plain-language guide](../docs/understanding-magicquant.md) and [application docs](../docs/index.md). You do not need to read the scientific material before running the CLI.

## Level 1 — See what it can do

- [Published models: results and reusable recipes](showcase.md) — measured examples, including recipe cloning and specialized packed-weight adaptation.
- [Original research overview and worked example](overview.md) — the intuition behind nonlinear size/fidelity wins.

## Level 2 — Understand the discovery engine

- [Learning from existing quantizations](docs/Learning-From-Existing-Quantizations.md) — tensor configuration sources.
- [Competitive native preservation](docs/Competitive-Native-Preservation.md) — strict versus competitive freezing, source-relative compression and mixed packed weights.
- [Prediction engine](docs/Prediction-Engine.md) — how isolation measurements guide candidate selection.
- [Nonlinear winners and survivor selection](docs/Nonlinear-Winners-And-Survivors.md) — why a candidate earns a place.
- [Bad trades, early pruning and search-space collapse](docs/Bad-Trades-And-Early-Pruning.md).
- [Regime-aware tensor search](docs/Regime-Aware-Search.md).
- [Configurable anchors and exact source preservation](../docs/configuration.md#discovery-anchor-and-prepared-gguf-source) — supported controls and their boundaries.

## Level 3 — Operations, evidence and reproducibility

- [Tensor graphing: stop rebuilding the same model](docs/Tensor-Graphing.md) — learn the idea, see worked examples and understand construction, deduplicated reuse and measured throughput.
- [Adaptive grouping](docs/Adaptive-Grouping.md) — follow a measured swap from whole groups down to individual layers.
- [GPU benchmark scheduling and measured topology planning](docs/GPU-Benchmark-Scheduling.md).
- [Pareto archives, release curation and reproducibility](docs/Pareto-Archives-And-Reproducibility.md).
- [Independently qualified components and resource-aware discovery](qualified-components.md) explains component fidelity, external recipe normalization, calibration, and deployment footprints.
- [Imatrix dataset](docs/Imatrix-Dataset.md).
- [Measurement evidence](../docs/measurement-evidence.md) — artifact identity, numerical routes and compatible reuse.
- [Discovery lab](../docs/discovery-lab.md) — controlled exact-map experiments and prediction replay.

## Level 4 — Original research records

The [campaign research index](../docs/research/README.md) is the canonical entry point for detailed protocols, exact values, source identities, failed experiments, and research dispositions. Start with these recent campaigns:

- [LFM3 small-model qualification](../docs/research/phase5.md) — fixed byte ceilings, separate domain comparisons and calibration research.
- [Packed preservation and configurable anchors](../docs/research/anchors-preservation.md) — initial real-model qualification.
- [Anchor science and preservation optimization](../docs/research/anchors-preservation-phase2.md) — the packed Qwen oracle and carrier-local prediction experiments.
- [Autonomous discovery qualification](../docs/research/anchors-preservation-phase3.md) — matched production comparisons.
- [Contextual selection](../docs/research/anchors-preservation-phase4.md) — rejected candidates, near-miss confirmation and independent reference scoring.
- [Final qualification and historical measurement dispositions](../docs/research/anchors-preservation-closure.md) — exact preservation audit and the limits of historical official-Gemma reference comparisons.

The [ledger](../docs/research/ledger.md) and [mechanism rationale](../docs/research/mechanisms.md) preserve the accumulated knowledge for future work. The records preserve the conditions and results of experiments; the application documentation describes current runtime behavior. Historical research gates are not the intended general-purpose architecture.
