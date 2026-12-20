# Architecture and contributor code map

## Execution flow

`src/MagicQuant/Program.cs` dispatches through `CommandCatalog`. Help returns before runtime initialization. A normal command reads and validates YAML/CLI/input paths before loading `Config.Current` and run state into `MQ.DB.Cache`. It records provenance, cleans stale scratch, checks dependencies, and invokes an `ICommand`. `--check-config` exits before those runtime changes.

`src/MagicQuant/Commands/QuantizationPipeline.cs` coordinates full discovery. `Evolution.cs` preserves the historical C# entry point and the CLI registry keeps `evolution` as an alias. The orchestrator should describe stage order; reusable behavior belongs in services.

1. Validate source model and initialize model-local paths.
2. Obtain model hash; prepare native GGUF and optional projector; review tensor grouping.
3. Resolve architecture family and tensor-group profile; register custom baselines; handle targeted relearn.
4. Acquire imatrix context, rebucket existing tensor truth when appropriate, and load/probe the hardware plan.
5. Establish native benchmark truth and compatibility, then run initial/continuation isolation samples.
6. Apply isolation policy and materialize the remaining candidate space in DuckDB.
7. Fit predictions, investigate contextual evidence, choose candidates, and validate them with real benchmarks.
8. Save the measured choices, present the compact or full selection, and preview the requested outputs. [Publication](publication.md) can use saved selections later.

The [research wiki](../wiki/index.md) is the source for the mathematical motivation. This guide maps the implementation, not a new algorithm specification.

## Where to change things

| Concern | Main files / services |
| --- | --- |
| CLI routing/help | `Program.cs`, `Commands/CommandCatalog.cs`, command `ShowHelp` methods |
| YAML shape and CLI overrides | `Configuration/MagicQuantYamlConfig.cs`, `MagicQuantYamlLoader.cs`, `config.default.yaml` |
| Baseline identity and roles | `MQ.DB/Models/BaselineQuants.cs`, `BaselineDefinitionResolver`, `HuggingFaceBaselineService` |
| Tensor grouping and profile review | `MQ.DB/tensor_groups.yaml`, `TensorGroupReviewService`, `TensorGroupProfileService`, `TensorGroupRebucketService` |
| Process/tool setup | `InitializeLlamaCpp`, `Helpers/LlamaBuilder`, `Helpers/PythonManager`, `HardwareHelper` |
| Native conversion and quantization | `NativeModelConversionService`, `QuantizationService`, `ExternalBaselineTensorParity`, `CloneManifestTensorMapBuildService` |
| Benchmark execution and GPU planning | `BenchmarkCommands`, `BenchmarkLogParser`, `BenchmarkService`, `BenchmarkGpuPlanning`, `LlamaGpuArgumentBuilder` |
| Isolation sampling and policy | `IsolationPlanningService`, `IsolationOptimizationService`, `Helpers/RuntimeSearchSpace` |
| SQLite measured truth | `MQ.DB/Data/MagicQuantContext.cs`, `MQ.DB/Models/DbModels`, `HybridBenchmarkRepository` |
| DuckDB candidate data | `QuantDatabaseService`, `RemainingCombinationStore`, `CombinationDuckDbSchema` |
| KLD prediction and final selection | `RankSafeKldPredictionService`, `PredictionGuidedHybridSelectionService`, `SmartBaselineTuningFallbackService` |
| Contextual anomaly/synergy evidence | `AnomalyWorkflowService`, `AnomalyRuleRepository`, `AnomalyAdjustedPredictionService` |
| Release artifacts | `HybridArtifactExportService`, `FinalArtifactNamingService`, `FinalReleaseMetadataService`, `ReadmeGenerationService` |
| Native process lifetime | `Runtime/ProcessRunner`, `NativeCommand`, `RunCancellation` |
| Run provenance | `RunProvenanceService` |
| Paths and lifecycle | `ModelArtifactPathService`, `ModelRuntimePathService`, `OutputPathService`, `CombinationDatabasePathService`, `ScratchStorageService` |

## Invariants worth protecting

- **Measured truth and prediction are different.** SQLite stores observations and context. DuckDB is a derived candidate/prediction workspace. Do not turn predictions into benchmark truth or silently substitute a standard family for a missing exact custom baseline measurement.
- **Identity is scoped.** Model hash, architecture family, tensor-group profile, baseline identity, and imatrix context determine which evidence may be reused. Similar display names are not sufficient.
- **Effective tensor assignments matter.** A carrier quant and an explicit group quant can describe the same effective assignment. Use existing resolvers and canonical baseline identities instead of inventing equality rules.
- **Runtime search state is mutable.** `RuntimeSearchSpace` controls the current allowed universe. Do not revive legacy static candidate lists as an authority.
- **Paths are contracts.** Writer and reader use `CombinationDatabasePathService` for the same DuckDB file. `OutputPathService` preserves command-specific destinations. Keep existing filenames, schema IDs, and serialized manifests stable unless a migration is part of the change.
- **Scratch is leased; downloads are durable.** Use `ScratchStorageService` leases for heavy temporary GGUF work, and durable external-baseline paths for reusable downloads. Do not add ad hoc cleanup of model roots.

## Campaign lifetime and concurrency

One CLI invocation owns the active configuration, model and search registries. `Config.Current` and `MQ.DB.Cache` are mutable process-wide state. Run separate campaigns in separate processes with isolated writable state. Workers within one campaign can still prepare and evaluate candidates concurrently.

The [test assembly](../tests/MagicQuant.Tests/AssemblyInfo.cs) disables parallel test execution because fixtures share these registries. See the [contributor guide](../CONTRIBUTING.md#testing-shared-state) for isolation practices.

## Construction, evaluation and publication

A tensor pack answers “do we have these bytes?” A measurement answers “how did this complete recipe score under these conditions?” A publication plan answers “which files will we distribute?” Changing one answer need not invalidate the others.

- [Pipeline startup](../src/MagicQuant/Commands/QuantizationPipeline.cs) connects the inventory and configured graph route.
- [Benchmarking](../src/MagicQuant/Services/BenchmarkService.cs) distinguishes compatible observations from evaluations that still need to run.
- [Finalist diagnostics](../src/MagicQuant/Services/StandaloneFinalistReconciliation.cs) are optional. They cannot reorder the selection.
- [Publication](publication.md) retains recipe provenance for builds, links and recipe-only entries.

`NativeModelConversionService` owns native artifact completion, while `QuantizationConcurrencyPlan` computes CPU/storage limits without IO. `IProcessRunner` permits failure/cancellation tests at that boundary. `RunCancellation` is an async-scoped bridge for legacy service APIs; new APIs should accept explicit cancellation tokens as well. Numerical policy and persisted evidence remain in their existing services.

## Evidence dependencies and production cost

Follow the [permanent engineering requirements](../AGENTS.md#permanent-production-engineering-requirements) for every feature. Start with physical measurements, then mappings and construction knowledge, then predictions and choices, then presentation. Track dependencies separately. A new ranking consumes existing observations. A new effective payload may require a new score. A changed file stamp may require a digest check without any new score.

Resolve compatible proof before downloads, planning, materialization or evaluation. Test historical absence, restart and a genuine mismatch. Budget the cumulative cost across the campaign and seek explicit owner approval for expanded requirements. See the [recovery ledger](research/evidence-recovery.md).

### Optional discovery inspection

[MQE-038](research/mqe038.md) uses the existing probe repository and measured
frontier as resume boundaries. Decisions can share a construction request key
only within the current run and still require the normal equivalent-evidence
binding. That experiment inspected subdivisions without ranking them. [Adaptive grouping](../wiki/docs/Adaptive-Grouping.md) explains how later discovery can measure local changes.

## Scored changes and physical identity

[Incremental discovery](research/mqe039.md) separates a reviewed evaluator's inactive prediction layers from strict component protection. Resolve inactivity from architecture, prediction-layer metadata and the evaluator contract. For comparisons normalize inactive entries to the current native payload. Preserve the measured observation and original graph. A full output recipe binds every payload including inactive tensors. Recheck the evaluated entries when substituting the current inactive entries. Never use projected bytes as a file integrity receipt.

A retained recipe is a cheap potential reuse signal. Successful reuse still requires compatible evaluation evidence. Keep local observations out of the parent recipe's key. Persist parent and donor edges even when graph entries are shared. Recursive descent carries the already measured half forward without another logical request.
