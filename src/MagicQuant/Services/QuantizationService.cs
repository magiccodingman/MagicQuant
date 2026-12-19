using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Runtime;
using MagicQuant.Models.Learning;
using MagicQuant.Services.Learning;
using MagicQuant.Services.Progress;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Microsoft.EntityFrameworkCore;
using Spectre.Console;

namespace MagicQuant.Services;

public enum SampleProcessState
{
    Completed = 1,
    Skipped = 2,
    Failed = 3
}

public sealed class SampleProcessingRecord
{
    public RequiredSamplePlan Plan { get; set; } = default!;
    public SampleProcessState State { get; set; }
    public string ModelName { get; set; } = string.Empty;
    public Guid? TensorComboId { get; set; }
    public Guid? BenchmarkId { get; set; }
    public string? Error { get; set; }
}

public sealed class SampleProcessingSummary
{
    public int Requested { get; set; }
    public int Completed { get; set; }
    public int Skipped { get; set; }
    public int Failed { get; set; }
    public List<SampleProcessingRecord> Records { get; set; } = new();
}

public partial class QuantizationService
{
    private readonly BenchmarkService _benchmarker;
    private readonly ModelArtifactPathService _paths;
    private readonly ScratchStorageService _scratchStorage;
    private readonly PythonManager _python;
    private readonly GgufMetadataReader _ggufMetadataReader;
    private VerifiedTensorGraphBuilder? _tensorGraphBuilder;
    private TensorInventoryStore? _tensorInventory;
    private string? _tensorGraphSourcePath;
    private string? _tensorGraphSourceSha256;

    internal void ConfigureTensorGraph(TensorInventoryStore store, IndexedTensorSource source, string inventoryDirectory)
    {
        _tensorInventory = store;
        _tensorGraphBuilder = new VerifiedTensorGraphBuilder(_python, store, source, inventoryDirectory);
        _tensorGraphSourcePath = source.Path;
        _tensorGraphSourceSha256 = source.Sha256;
    }
    private readonly SemaphoreSlim _cpuQuantLock;
    private readonly int _quantThreadsPerProcess;
    private readonly int _maxConcurrentQuantizations;
    private readonly int? _physicalQuantizationLimit = Config.Current.Discovery.MaximumPhysicalQuantizations;
    private int _physicalQuantizations;
    private readonly ImatrixService _imatrixService;
    private readonly HuggingFaceBaselineService _huggingFaceBaselineService;
    private readonly ConcurrentDictionary<int, string> _missingBaselineCalibration = new();
    private sealed record MeasuredExternalRecipe(string CanonicalKey, string Evidence);
    private readonly ConcurrentDictionary<string, MeasuredExternalRecipe> _measuredExternalRecipes
        = new(StringComparer.Ordinal);

    private readonly ConcurrentDictionary<string, PinnedGgufDonor> _prefetchedDirectories = new(StringComparer.Ordinal);

    private readonly TensorGroupingAuditService _tensorGroupingAuditService;
    private readonly TensorLearningDiagnosticWriter _tensorLearningDiagnosticWriter;

    private const byte UnknownTensorGroupId = 255;

    private static readonly Lazy<Dictionary<string, string>> QuantAliasLookup =
        new(BuildQuantAliasLookup, LazyThreadSafetyMode.ExecutionAndPublication);

    public QuantizationService(BenchmarkService benchmarker)
    {
        _benchmarker = benchmarker ?? throw new ArgumentNullException(nameof(benchmarker));
        _python = _benchmarker._pyManager;
        _ggufMetadataReader = new GgufMetadataReader(_python);

        if (string.IsNullOrWhiteSpace(Cache.ModelMagicQuantDirectory))
            throw new Exception(
                "Cache.ModelMagicQuantDirectory not set. The pipeline must set this before quantization starts.");

        if (string.IsNullOrWhiteSpace(Cache.ModelDirectory))
            throw new Exception("Cache.ModelDirectory not set. The pipeline must set this before quantization starts.");

        if (string.IsNullOrWhiteSpace(Cache.LlamaBin))
            throw new Exception("Cache.LlamaBin not set. Initialization must complete before quantization starts.");

        _paths = new ModelArtifactPathService();
        _scratchStorage = new ScratchStorageService(_paths);
        _imatrixService = new ImatrixService();
        _huggingFaceBaselineService = new HuggingFaceBaselineService(_python);
        _tensorGroupingAuditService = new TensorGroupingAuditService();
        _tensorLearningDiagnosticWriter = new TensorLearningDiagnosticWriter();

        Directory.CreateDirectory(_paths.GgufDir);
        Directory.CreateDirectory(_paths.BenchDir);
        Directory.CreateDirectory(_paths.QuantizationLogsDir);

        int threadCount = Cache.SysInfo?.ThreadCount ?? Environment.ProcessorCount;

        int scratchWriterCapacity = _scratchStorage.WriterCapacity;
        int budgetedWriterCapacity = OperatingSystem.IsLinux()
            ? (int)Math.Min(threadCount, scratchWriterCapacity *
                Math.Min(threadCount, decimal.Ceiling(Config.Current.Hardware.ScratchCapacityMultiplier)))
            : scratchWriterCapacity;
        var cpuPlan = QuantizationConcurrencyPlan.Create(threadCount, budgetedWriterCapacity);
        int reservedThreads = cpuPlan.ReservedThreads;
        int usableThreads = cpuPlan.UsableThreads;
        int naturalConcurrentQuantizations = cpuPlan.NaturalConcurrency;
        _maxConcurrentQuantizations = cpuPlan.Concurrency;
        _quantThreadsPerProcess = cpuPlan.ThreadsPerProcess;

        _cpuQuantLock = new SemaphoreSlim(
            _maxConcurrentQuantizations,
            _maxConcurrentQuantizations);

        AnsiConsole.MarkupLine(
            $"[grey]Quantization CPU plan:[/] " +
            $"threads={threadCount}, reserved={reservedThreads}, usable={usableThreads}, " +
            $"naturalConcurrent={naturalConcurrentQuantizations}, " +
            $"scratchWriterCapacity={scratchWriterCapacity}, " +
            $"concurrent={_maxConcurrentQuantizations}, " +
            $"threads/process={_quantThreadsPerProcess}");
    }

    public static void ValidateQuantNameNormalizationOrThrow()
    {
        var collisions = TensorWeightScheme.All
            .Where(x => !x.Names.IsDefaultOrEmpty)
            .SelectMany(s => s.Names.Select(name => new
            {
                SchemeId = s.UniqueId,
                Canonical = s.Names[0],
                Alias = CanonicalizeQuantToken(name)
            }))
            .GroupBy(x => x.Alias, StringComparer.Ordinal)
            .Where(g => g.Select(x => x.SchemeId).Distinct().Count() > 1)
            .Select(g => $"{g.Key} => {string.Join(", ", g.Select(x => x.Canonical).Distinct(StringComparer.Ordinal))}")
            .ToList();

        if (collisions.Count > 0)
        {
            throw new InvalidOperationException(
                "Quant alias registry has conflicting aliases across TensorWeightScheme definitions: " +
                string.Join(" | ", collisions));
        }
    }

    // ----------------------------------------------------------------
    // Batch processing
    // ----------------------------------------------------------------

    public Task<SampleProcessingSummary> ProcessHybridBatchAsync(
        IReadOnlyCollection<HybridQuant> quants,
        CancellationToken ct = default)
        => ProcessHybridBatchAsync(quants, progressOptions: null, ct);

    public async Task<SampleProcessingSummary> ProcessHybridBatchAsync(
        IReadOnlyCollection<HybridQuant> quants,
        StageProgressOptions? progressOptions,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (quants == null)
            throw new ArgumentNullException(nameof(quants));

        var shimmedPlans = quants
            .Select((quant, index) => new RequiredSamplePlan
            {
                Kind = RequiredSampleKind.GroupIsolationContinuation,
                Key = $"legacy:{index}",
                Description = "Legacy batch item",
                Quant = quant
            })
            .ToList();

        return await ProcessHybridBatchAsync(shimmedPlans, progressOptions, ct);
    }

    public Task<SampleProcessingSummary> ProcessHybridBatchAsync(
        IReadOnlyCollection<RequiredSamplePlan> plans,
        CancellationToken ct = default)
        => ProcessHybridBatchAsync(plans, progressOptions: null, ct);

    public async Task<SampleProcessingSummary> ProcessHybridBatchAsync(
        IReadOnlyCollection<RequiredSamplePlan> plans,
        StageProgressOptions? progressOptions,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (plans == null)
            throw new ArgumentNullException(nameof(plans));

        if (plans.Count == 0)
        {
            return new SampleProcessingSummary
            {
                Requested = 0,
                Records = new List<SampleProcessingRecord>()
            };
        }

        using var batchTrace = PipelineTrace.Begin("candidate.batch");
        if (batchTrace != null)
        {
            var candidates = plans.Select(plan => TensorConfigIdentity.ToKey((TensorConfig)plan.Quant)).ToArray();
            PipelineTrace.Event("brrr.batch-request-start", new { candidates });
            IReadOnlyList<string>? ready = null;
            if (_tensorGraphBuilder != null && _tensorInventory != null &&
                _tensorGraphSourcePath is string primaryPath && _tensorGraphSourceSha256 is string primarySha)
            {
                using var readinessTrace = PipelineTrace.Begin("brrr.request-inventory-snapshot");
                try
                {
                    ready = await _tensorInventory.CaptureVerifiedEncodingReadinessAsync(primarySha, primaryPath, ct);
                }
                catch (Exception ex) when (ex is IOException or Microsoft.Data.Sqlite.SqliteException or UnauthorizedAccessException)
                {
                    readinessTrace?.SetOutcome(new { reason = ex.GetType().Name });
                }
            }
            PipelineTrace.Event("brrr.batch-requests-issued", new
            {
                candidates,
                verifiedEncodings = ready,
                sourceSha256 = ready == null ? null : _tensorGraphSourceSha256,
            });
        }
        var records = new ConcurrentBag<SampleProcessingRecord>();
        var stageProgress = progressOptions != null && progressOptions.Total > 0
            ? new StageProgressTracker(progressOptions)
            : null;

        await EnsureBaseModelFileAsync(false);

        var learnableBaselinePlans = plans
            .Where(p => IsLearnableBaselineRun(p.Quant))
            .OrderBy(p => p.Quant.BaseQuant.UniqueId)
            .ToList();

        var duplicateLearnableNames = learnableBaselinePlans
            .Select(p => GenerateHybridName(p.Quant))
            .GroupBy(x => x, StringComparer.Ordinal)
            .Where(g => g.Count() > 1)
            .Select(g => g.Key)
            .ToList();

        if (duplicateLearnableNames.Count > 0)
        {
            throw new InvalidOperationException(
                "Duplicate learnable baseline output names were queued in the same batch: " +
                string.Join(", ", duplicateLearnableNames));
        }

        int baselineWorkerCount = CalculateBatchWorkerCount(learnableBaselinePlans.Count);
        if (batchTrace != null)
        {
            PipelineTrace.Event("brrr.batch-actionable", new
            {
                stage = "learning-baseline",
                workerCount = baselineWorkerCount,
                candidates = learnableBaselinePlans.Select(plan => TensorConfigIdentity.ToKey((TensorConfig)plan.Quant)).ToArray(),
            });
        }

        await Parallel.ForEachAsync(
            learnableBaselinePlans,
            new ParallelOptions
            {
                MaxDegreeOfParallelism = baselineWorkerCount,
                CancellationToken = ct
            },
            async (baselinePlan, token) =>
            {
                records.Add(await ExecutePlanAsync(
                    baselinePlan,
                    stageProgress,
                    allowIndependentGpuTopology: learnableBaselinePlans.Count > 1,
                    ct: token));
            });

        var remainingPlans = plans.Except(learnableBaselinePlans).ToList();
        var equivalenceMap = await BuildIsolationDeduplicationPlanAsync(remainingPlans, ct);

        var planByKey = remainingPlans.ToDictionary(p => p.Key, StringComparer.Ordinal);
        var primaryGroups = new List<(RequiredSamplePlan Source, List<RequiredSamplePlan> Duplicates)>();

        foreach (var plan in remainingPlans)
        {
            ct.ThrowIfCancellationRequested();

            if (!equivalenceMap.TryGetValue(plan.Key, out var sourceKey) ||
                string.IsNullOrWhiteSpace(sourceKey) ||
                string.Equals(sourceKey, plan.Key, StringComparison.Ordinal))
            {
                primaryGroups.Add((plan, new List<RequiredSamplePlan>()));
                continue;
            }

            if (!planByKey.TryGetValue(sourceKey, out _))
            {
                primaryGroups.Add((plan, new List<RequiredSamplePlan>()));
            }
        }

        var groupBySource = primaryGroups.ToDictionary(g => g.Source.Key, g => g, StringComparer.Ordinal);
        foreach (var plan in remainingPlans)
        {
            if (!equivalenceMap.TryGetValue(plan.Key, out var sourceKey) ||
                string.IsNullOrWhiteSpace(sourceKey) ||
                string.Equals(sourceKey, plan.Key, StringComparison.Ordinal))
            {
                continue;
            }

            if (groupBySource.TryGetValue(sourceKey, out var group))
                group.Duplicates.Add(plan);
        }

        int workerCount = CalculateBatchWorkerCount(primaryGroups.Count);
        if (batchTrace != null)
        {
            PipelineTrace.Event("brrr.batch-actionable", new
            {
                stage = "remaining-primary",
                workerCount = workerCount,
                candidates = primaryGroups.Select(group => group.Source).Select(plan => TensorConfigIdentity.ToKey((TensorConfig)plan.Quant)).ToArray(),
            });
        }

        await Parallel.ForEachAsync(
            primaryGroups,
            new ParallelOptions { MaxDegreeOfParallelism = workerCount, CancellationToken = ct },
            async (group, token) =>
            {
                var primary = await ExecutePlanAsync(group.Source, stageProgress,
                    allowIndependentGpuTopology: primaryGroups.Count > 1, ct: token);
                records.Add(primary);

                foreach (var duplicatePlan in group.Duplicates)
                {
                    token.ThrowIfCancellationRequested();
                    if (primary.State == SampleProcessState.Failed && Config.Current.Discovery.DeduplicateValidationMaps &&
                        duplicatePlan.TargetGroupId == null)
                    {
                        string name = GetHybridName(duplicatePlan.Quant);
                        records.Add(new SampleProcessingRecord { Plan = duplicatePlan, State = SampleProcessState.Failed,
                            ModelName = name, Error = $"Equivalent request {group.Source.Key} failed. {primary.Error}" });
                        stageProgress?.ReportFinished(SampleProcessState.Failed, name, TimeSpan.Zero);
                        PipelineTrace.Event("candidate.terminal", new { key = TensorConfigIdentity.ToKey((TensorConfig)duplicatePlan.Quant),
                            state = "Failed", reason = "equivalent-request-failed", source = group.Source.Key });
                        continue;
                    }
                    records.Add(await ExecuteDuplicatePlanAsync(
                        group.Source,
                        duplicatePlan,
                        stageProgress,
                        allowIndependentGpuTopology: primaryGroups.Count > 1,
                        ct: token));
                }
            });

        var finalRecords = records.OrderBy(x => x.Plan.Key, StringComparer.Ordinal).ToList();

        var summary = new SampleProcessingSummary
        {
            Requested = plans.Count,
            Completed = finalRecords.Count(x => x.State == SampleProcessState.Completed),
            Skipped = finalRecords.Count(x => x.State == SampleProcessState.Skipped),
            Failed = finalRecords.Count(x => x.State == SampleProcessState.Failed),
            Records = finalRecords
        };
        batchTrace?.SetOutcome(new { phase = progressOptions?.StageName, summary.Requested,
            summary.Completed, summary.Skipped, summary.Failed, baselineWorkerCount, workerCount });
        return summary;
    }


    internal void RestoreMeasuredAliases(PredictionGuidedSelectionResult selection)
    {
        // Recovery of a completed selection only. Do not infer or authorize new
        // measurements from legacy normalization reports.
        var measured = selection.MeasuredSnapshots.Where(x => x.Quant.Tensors.Count == 0)
            .Select(x => x.Quant.BaseQuant.UniqueId).ToHashSet();
        foreach (var baseline in BaselineQuants.GetAllRecognizedBaselines().Where(IsCompetitiveExternalRecipe))
        {
            if (measured.Contains(baseline.UniqueId)) continue;
            string directory = _paths.GetBenchmarkDir(GetHybridName(HybridQuant.CreatePureBaseline(baseline)));
            string path = Path.Combine(directory, "external-recipe.provider-recipe-normalization.json");
            if (!File.Exists(path)) continue;
            using var report = JsonDocument.Parse(File.ReadAllBytes(path));
            if (report.RootElement.TryGetProperty("SourceRelativePlans", out var plans) &&
                plans.TryGetProperty("PreservedConstructionIdentity", out var preserved) &&
                preserved.GetString() is { Length: 64 } fingerprint &&
                plans.GetProperty("CompetitiveConstructionIdentity").GetString() == fingerprint)
                BaselineQuants.ExcludeDuplicateDynamicBaseline(baseline.UniqueId);
        }
    }

    internal async Task PrefetchPinnedProviderDirectoriesAsync(
        IReadOnlyList<MagicQuant.Configuration.ResolvedCustomBaselineSpec> enabled, CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux() || !Config.Current.Baselines.PreferPinnedDirectory)
            return;

        var candidates = enabled.Where(spec => !OneBitSearch.Blocks(spec.DynamicBaselineId) && spec.AllowAsLearningBaseline &&
                (Cache.IsImatrixAvailable || !spec.RequiresImatrix) &&
                spec.Revision is { Length: 40 } revision && revision.All(Uri.IsHexDigit))
            .Select(spec => BaselineQuants.GetAllRecognizedBaselines()
                .FirstOrDefault(baseline => baseline.CanonicalKey == spec.CanonicalKey))
            .OfType<BaselineQuants>()
            .ToArray();

        await Parallel.ForEachAsync(candidates,
            new ParallelOptions { MaxDegreeOfParallelism = 2, CancellationToken = ct },
            async (baseline, token) =>
            {
                if (!ShouldForceBaselineRelearn(baseline) && (await PriorProviderDecisionAsync(baseline, token) == true ||
                    await HasLearnedTruthForBaselineAsync(baseline, token)))
                    return;
                using var trace = PipelineTrace.Begin("baseline.provider-prefetch");
                var directory = await _huggingFaceBaselineService.TryReadPinnedDirectoryAsync(baseline, _paths.GgufDir, token);
                if (directory != null && !ExcludeOneBit(baseline, directory.Metadata.TensorTypes.Values))
                    _prefetchedDirectories.TryAdd(baseline.CanonicalKey, directory);
                trace?.SetOutcome(new { available = directory != null, fetchedBytes = directory?.BytesFetched });
            });
    }

    private static long GetScratchCapacityBudget(long authoritativeBytes) =>
        OperatingSystem.IsLinux() && authoritativeBytes > 0
            ? ScratchCapacityReservations.BudgetForSource(authoritativeBytes, Config.Current.Hardware.ScratchCapacityMultiplier)
            : 0;

    private int CalculateBatchWorkerCount(int itemCount)
    {
        if (itemCount <= 0 || Config.Current.Discovery.SerialCandidatePreparation)
            return 1;

        return Math.Max(1, Math.Min(
            itemCount,
            _maxConcurrentQuantizations + _benchmarker.CurrentPreparationLookahead));
    }


    private async Task<SampleProcessingRecord> ExecutePlanAsync(
        RequiredSamplePlan plan,
        StageProgressTracker? progress,
        bool allowIndependentGpuTopology,
        CancellationToken ct)
    {
        var record = new SampleProcessingRecord
        {
            Plan = plan,
            ModelName = GenerateHybridName(plan.Quant)
        };
        var sw = Stopwatch.StartNew();

        try
        {
            var state = await ProcessHybridQuantAsync(
                plan.Quant,
                allowIndependentGpuTopology,
                ct);
            sw.Stop();
            record.State = state;

            var identity = await ResolveBenchmarkIdentityAsync(plan.Quant, ct);
            record.TensorComboId = identity.TensorComboId;
            record.BenchmarkId = identity.BenchmarkId;

            PipelineTrace.Event("candidate.terminal", new { key = TensorConfigIdentity.ToKey((TensorConfig)plan.Quant), state = state.ToString(), benchmarkId = record.BenchmarkId });
            progress?.ReportFinished(state, record.ModelName, sw.Elapsed);
            return record;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            sw.Stop();
            record.State = SampleProcessState.Failed;
            record.Error = ex.Message;

            AnsiConsole.MarkupLine($"[red]Sample failed:[/] {Markup.Escape(record.ModelName)}");
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(ex.Message)}[/]");

            PipelineTrace.Event("candidate.terminal", new { key = TensorConfigIdentity.ToKey((TensorConfig)plan.Quant), state = "Failed", reason = ex.GetType().Name });
            progress?.ReportFinished(SampleProcessState.Failed, record.ModelName, sw.Elapsed);
            return record;
        }
    }

    private async Task<SampleProcessingRecord> ExecuteDuplicatePlanAsync(
        RequiredSamplePlan sourcePlan,
        RequiredSamplePlan duplicatePlan,
        StageProgressTracker? progress,
        bool allowIndependentGpuTopology,
        CancellationToken ct)
    {
        using var trace = !PipelineTrace.Enabled ? null : PipelineTrace.Begin("candidate.equivalence",
            TensorConfigIdentity.ToKey((TensorConfig)duplicatePlan.Quant));
        var record = new SampleProcessingRecord
        {
            Plan = duplicatePlan,
            ModelName = GenerateHybridName(duplicatePlan.Quant)
        };
        var sw = Stopwatch.StartNew();

        try
        {
            bool cloned = await CloneEquivalentIsolationBenchmarkAsync(sourcePlan, duplicatePlan, ct);

            trace?.SetOutcome(new { cloned, dependsOn = TensorConfigIdentity.ToKey((TensorConfig)sourcePlan.Quant) });
            if (cloned)
            {
                var identity = await ResolveBenchmarkIdentityAsync(duplicatePlan.Quant, ct);
                record.State = SampleProcessState.Completed;
                record.TensorComboId = identity.TensorComboId;
                record.BenchmarkId = identity.BenchmarkId;
                progress?.ReportFinished(
                    SampleProcessState.Completed,
                    record.ModelName,
                    duration: TimeSpan.Zero,
                    countForEtaOverride: false);
                sw.Stop();
                PipelineTrace.Event("candidate.terminal", new
                {
                    key = TensorConfigIdentity.ToKey((TensorConfig)duplicatePlan.Quant), state = "Deduplicated", benchmarkId = record.BenchmarkId,
                });
                return record;
            }

            sw.Stop();
            return await ExecutePlanAsync(
                duplicatePlan,
                progress,
                allowIndependentGpuTopology,
                ct);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            sw.Stop();
            record.State = SampleProcessState.Failed;
            record.Error = ex.Message;

            AnsiConsole.MarkupLine($"[red]Sample failed:[/] {Markup.Escape(record.ModelName)}");
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(ex.Message)}[/]");

            PipelineTrace.Event("candidate.terminal", new
            {
                key = TensorConfigIdentity.ToKey((TensorConfig)duplicatePlan.Quant),
                state = "Failed", reason = ex.GetType().Name,
            });
            progress?.ReportFinished(SampleProcessState.Failed, record.ModelName, sw.Elapsed);
            return record;
        }
    }

    internal async Task<(Guid? TensorComboId, Guid? BenchmarkId)> ResolveBenchmarkIdentityAsync(
        HybridQuant quant,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(Cache.CurrentModelId))
            throw new InvalidOperationException("Cache.CurrentModelId is not set.");

        var lookup = BuildTensorLookup(quant);

        await using var db = new MagicQuantContext();

        var scopedAiModelHashId = await ResolveCurrentScopedAiModelHashIdOrNullAsync(db, ct);

        if (scopedAiModelHashId == null)
            return (null, null);

        var imatrixDefinitionId =
            await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, scopedAiModelHashId.Value,
                createIfMissing: false, ct);

        var comboId = await db.TensorCombos
            .AsNoTracking()
            .Where(x =>
                x.BaseQuant == lookup.BaseQuant &&
                x.Embeddings == lookup.Embeddings &&
                x.LmHead == lookup.LmHead &&
                x.AttnQ == lookup.AttnQ &&
                x.AttnKV == lookup.AttnKV &&
                x.AttnOutput == lookup.AttnOutput &&
                x.FfnUpGate == lookup.FfnUpGate &&
                x.FfnDown == lookup.FfnDown &&
                x.MoeExperts == lookup.MoeExperts &&
                x.MoeRouter == lookup.MoeRouter)
            .Select(x => x.Id)
            .FirstOrDefaultAsync(ct);

        if (comboId == Guid.Empty)
            return (null, null);

        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();

        var benchmarkId = await db.AiBenchmarks
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.AiModelHashId == scopedAiModelHashId.Value &&
                        x.ImatrixDefinitionId == imatrixDefinitionId &&
                        x.TensorComboId == comboId)
            .Select(x => x.Id)
            .FirstOrDefaultAsync(ct);

        return (comboId, benchmarkId == Guid.Empty ? null : benchmarkId);
    }

    public async Task<SampleProcessState> ProcessHybridQuantAsync(
        HybridQuant quant,
        bool allowIndependentGpuTopology = true,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (OneBitSearch.Blocks((TensorConfig)quant)) return SampleProcessState.Skipped;
        string modelName = GenerateHybridName(quant);
        using var trace = !PipelineTrace.Enabled ? null : PipelineTrace.Begin("candidate.evaluate",
            TensorConfigIdentity.ToKey((TensorConfig)quant));
        string modelBenchDir = _paths.GetBenchmarkDir(modelName);
        string baseLogitsDir = GetBaseLogitsDirectory();

        DateTime startedUtc = DateTime.UtcNow;
        bool forceBaselineRelearn = ShouldForceBaselineRelearn(quant.BaseQuant);
        bool pureExternalBaseline = ShouldDownloadExternalBaselineInsteadOfQuantizing(quant);
        if (pureExternalBaseline && !forceBaselineRelearn && IsCompetitiveExternalRecipe(quant.BaseQuant) &&
            await PriorProviderDecisionAsync(quant.BaseQuant, ct) == true)
        {
            BaselineQuants.ExcludeDuplicateDynamicBaseline(quant.BaseQuant.UniqueId);
            trace?.SetOutcome(new { route = "retained-identical-external-recipe" });
            return SampleProcessState.Skipped;
        }
        bool baselineLearnedTruthExists = await HasLearnedTruthForBaselineAsync(quant.BaseQuant, ct);

        if (!forceBaselineRelearn && baselineLearnedTruthExists && await _benchmarker.TryReuseExistingBenchmarksAsync(
                quantConfig: quant,
                modelPath: string.Empty,
                benchDir: modelBenchDir,
                klLogitsDir: baseLogitsDir,
                domainsOverride: new[] { "general" },
                allowIndependentGpuTopology: allowIndependentGpuTopology))
        {
            AnsiConsole.MarkupLine($"[grey]Reused existing benchmark artifacts:[/] {Markup.Escape(modelName)}");
            trace?.SetOutcome(new { route = "benchmark-reuse" });
            return SampleProcessState.Skipped;
        }

        PinnedGgufDonor? pinnedDirectory = null;
        ExternalBaselineTensorParityResult? pinnedParity = null;
        string? nativeInput = null;
        if (pureExternalBaseline && (forceBaselineRelearn || !baselineLearnedTruthExists) &&
            Config.Current.Baselines.PreferPinnedDirectory)
        {
            using var providerTrace = PipelineTrace.Begin("baseline.provider-directory");
            bool prefetched = _prefetchedDirectories.TryRemove(quant.BaseQuant.CanonicalKey, out pinnedDirectory);
            if (!prefetched)
                pinnedDirectory = await _huggingFaceBaselineService.TryReadPinnedDirectoryAsync(
                    quant.BaseQuant, _paths.GgufDir, ct);
            providerTrace?.SetOutcome(new { route = pinnedDirectory == null ? "ordinary" : "pinned-type-map",
                prefetched, fetchedBytes = prefetched ? 0 : pinnedDirectory?.BytesFetched, shardCount = pinnedDirectory?.Shards.Count });
            if (pinnedDirectory != null)
            {
                if (ExcludeOneBit(quant.BaseQuant, pinnedDirectory.Metadata.TensorTypes.Values))
                    return SampleProcessState.Skipped;
                nativeInput = await EnsureBaseModelFileAsync();
                var nativeMetadata = await ReadExternalParitySourceAsync(nativeInput, _paths.GgufDir, ct);
                pinnedParity = ExternalBaselineTensorParity.ValidateOrThrow(nativeMetadata, pinnedDirectory.Metadata,
                    Config.Current.Discovery.ExactSourceComponentTensorNames);
            }
        }
        string inputPath = nativeInput ?? await GetEffectiveInputModelPathAsync(
            quant,
            forceBaselineRelearn,
            baselineLearnedTruthExists,
            ct);

        string? disposableExternalBaselinePath = pureExternalBaseline &&
                                                 IsPathInsideExternalBaselineCacheRoot(inputPath)
            ? inputPath
            : null;

        try
        {
            PreparedExternalBaselineBuild? preparedExternalBaseline = null;
            if (pureExternalBaseline)
            {
                Directory.CreateDirectory(modelBenchDir);
                preparedExternalBaseline = await PrepareExternalBaselineRebuildAsync(
                    quant, inputPath, Path.Combine(modelBenchDir, "external-recipe"),
                    modelBenchDir, forceBaselineRelearn, ct, pinnedParity);
                if (preparedExternalBaseline == null ||
                    ExcludeOneBit(quant.BaseQuant, preparedExternalBaseline.NormalizedOverrides.Values))
                    return SampleProcessState.Skipped;
                if (preparedExternalBaseline.LearningTruthPersisted)
                {
                    baselineLearnedTruthExists = true;
                    // Keep the ordinary live evaluation checks. A recovered map
                    // never confers measurement compatibility by itself.
                    if (await _benchmarker.TryReuseExistingBenchmarksAsync(quant, string.Empty, modelBenchDir,
                            baseLogitsDir, ["general"], allowIndependentGpuTopology))
                    {
                        trace?.SetOutcome(new { route = "benchmark-reuse" });
                        return SampleProcessState.Skipped;
                    }
                }
                if (preparedExternalBaseline.DuplicateCompetitiveRecipe)
                {
                    await RecordProviderDecisionAsync(quant.BaseQuant, true, ct);
                    BaselineQuants.ExcludeDuplicateDynamicBaseline(quant.BaseQuant.UniqueId);
                    trace?.SetOutcome(new { route = "identical-preserved-external-recipe" });
                    return SampleProcessState.Skipped;
                }
            }

            using var externalClaim = preparedExternalBaseline?.ConstructionIdentity is { } externalIdentity
                ? await ScratchDeviceWriterLease.AcquireScopedKeyAsync($"external-measurement:{externalIdentity}", ct)
                : null;
            if (preparedExternalBaseline != null && !forceBaselineRelearn &&
                await TryReusePreparedExternalBaselineAsync(quant, preparedExternalBaseline, modelBenchDir,
                    baseLogitsDir, allowIndependentGpuTopology, ct))
            {
                trace?.SetOutcome(new { route = "equivalent-external-recipe-reuse" });
                return SampleProcessState.Skipped;
            }

            ScratchArtifactKind leaseKind = pureExternalBaseline
                ? ScratchArtifactKind.ExternalBaselineRebuild
                : quant.BaseQuant.IsExternalRepositoryBaseline
                    ? ScratchArtifactKind.ExternalBaselineNormalizedSample
                    : ScratchArtifactKind.QuantizedSample;

            long reservationBytes = Config.Current.Hardware.ExperimentalScratchOverlap &&
                                    leaseKind == ScratchArtifactKind.QuantizedSample
                ? checked(new FileInfo(inputPath).Length * 2)
                : 0;
            long authoritativeBytes = new FileInfo(nativeInput ?? _paths.GetNativeBaseGgufPath()).Length;
            long capacityBudget = GetScratchCapacityBudget(authoritativeBytes);
            if (capacityBudget > 0)
                reservationBytes = authoritativeBytes;
            bool planGraphBeforeConstruction = _tensorGraphBuilder != null;
            await using var preparationLease = await _scratchStorage.AcquireAsync(
                planGraphBeforeConstruction ? ScratchArtifactKind.MetadataRead : leaseKind, modelName, ct: ct,
                reservationBytes: planGraphBeforeConstruction ? 0 : reservationBytes,
                capacityBudgetBytes: planGraphBeforeConstruction ? 0 : capacityBudget);
            var lease = preparationLease;
            if (!forceBaselineRelearn && baselineLearnedTruthExists &&
                await _benchmarker.TryReuseExistingBenchmarksAsync(quant, string.Empty, modelBenchDir,
                    baseLogitsDir, ["general"], allowIndependentGpuTopology))
            {
                trace?.SetOutcome(new { route = "benchmark-reuse-after-scratch" });
                return SampleProcessState.Skipped;
            }

            string benchmarkModelPath = lease.GgufPath;
            var stageMilliseconds = new Dictionary<string, double>(StringComparer.Ordinal)
            {
                ["scratch_queue_wait"] = lease.WaitMilliseconds
            };

            try
            {
                QuantizationExecutionReport? quantizationReport = null;
                string? graphFallbackReason = null;
                HybridQuant quantToExecute = quant;
                string constructionInput = inputPath;
                IReadOnlyDictionary<string, string>? temporaryCarrierOverrides = null;
                bool providerTruthPersisted = false;

                // This branch can only return a graph; it never calls the normal writer.
                // Calibrated encoding takes the shared CPU permit after its disk claim.
                bool holdsCpuPermit = !planGraphBeforeConstruction;
                var quantizationClock = Stopwatch.StartNew();
                if (holdsCpuPermit)
                {
                    using (PipelineTrace.Begin("queue.cpu-preparation"))
                        await _cpuQuantLock.WaitAsync(ct);
                }
                stageMilliseconds["cpu_queue_wait"] = quantizationClock.Elapsed.TotalMilliseconds;
                quantizationClock.Restart();
                try
                {
                    if (preparedExternalBaseline != null)
                    {
                        providerTruthPersisted = preparedExternalBaseline.LearningTruthPersisted;
                        constructionInput = preparedExternalBaseline.NativeSourcePath;
                        temporaryCarrierOverrides = preparedExternalBaseline.NormalizedOverrides;
                        if (pinnedDirectory != null)
                        {
                            await BenchmarkEvidenceService.AtomicWriteAsync(lease.PrimaryLogPath + ".donor-directory.json",
                                new
                                {
                                    Provenance = "pinned-provider-type-map",
                                    pinnedDirectory.BytesFetched,
                                    Shards = pinnedDirectory.Shards.Select(shard => new
                                    {
                                        shard.Source,
                                        shard.BytesFetched,
                                        shard.DirectorySha256,
                                    }),
                                    pinnedDirectory.Metadata.TensorTypes,
                                }, ct);
                        }
                        AnsiConsole.MarkupLine(
                            $"[cyan]Rebuilding normalized benchmark artifact for custom baseline:[/] {Markup.Escape(quant.BaseQuant.Names[0])}");
                        quantizationReport = await RunLlamaQuantizeAsync(
                            constructionInput, lease.GgufPath, quant, temporaryCarrierOverrides,
                            logPath: lease.PrimaryLogPath, metadataWorkingDirectory: lease.LeaseDirectory, ct: ct,
                            deferQualifiedSelectedBuild: planGraphBeforeConstruction,
                            selectedGraphOnly: planGraphBeforeConstruction);
                    }
                    else
                    {
                        (quantToExecute, temporaryCarrierOverrides) = ResolveExportCarrier(quant);

                        quantizationReport = await RunLlamaQuantizeAsync(
                            inputPath,
                            lease.GgufPath,
                            quantToExecute,
                            temporaryCarrierOverrides: temporaryCarrierOverrides,
                            logPath: lease.PrimaryLogPath,
                            metadataWorkingDirectory: lease.LeaseDirectory,
                            ct: ct,
                            deferQualifiedSelectedBuild: planGraphBeforeConstruction,
                            selectedGraphOnly: planGraphBeforeConstruction);
                    }
                }
                finally
                {
                    stageMilliseconds["quantization_with_preparation"] = quantizationClock.Elapsed.TotalMilliseconds;
                    if (holdsCpuPermit)
                        _cpuQuantLock.Release();
                }

                // Check already resolved formats before either scoring path. Never rescan the GGUF.
                if (OneBitSearch.Disabled && quantizationReport is { } report &&
                    (report.PreparedCalibratedRecipe?.Entries.Any(e => OneBitSearch.IsFormat(e.Type)) == true ||
                     report.SelectedRecipeTypes?.Any(OneBitSearch.IsFormat) == true ||
                     report.OutputMetadata?.TensorTypes.Values.Any(OneBitSearch.IsFormat) == true ||
                     report.ResolvedOverrides.Any(o => OneBitSearch.IsFormat(o.SchemeName))))
                {
                    AnsiConsole.WriteLine($"One-bit search disabled. Skipping {modelName} (resolved tensor).");
                    return SampleProcessState.Skipped;
                }

                if (quantizationReport?.SelectedGraph is { } graph)
                {
                    // A selected load reads retained inventory payloads. It has no
                    // staged GGUF to protect while waiting for the evaluator.
                    if (quantizationReport.PreparedNativeMetadata == null)
                        await preparationLease.DisposeAsync();
                    if (preparedExternalBaseline?.HasPreparedLearningTruth == true && !providerTruthPersisted)
                    {
                        await _benchmarker.EnsureUnmeasuredBenchmarkIdentityAsync(quant, ct);
                        await PersistLearnedBaselineTensorMapFromPreparedAsync(quant, preparedExternalBaseline, ct);
                        providerTruthPersisted = true;
                    }
                    var selected = await _benchmarker.TryRunSelectedGraphAsync(quant, _tensorInventory!,
                        graph.Load, graph.Layout, modelBenchDir, baseLogitsDir, allowIndependentGpuTopology, ct,
                        quantizationReport.SourcePreservationFootprint, quantizationReport.SelectedClassCandidate,
                        (evidence, exactControl, token) => MeasurePairedCompositionControlAsync(quant, quantizationReport,
                            modelBenchDir, baseLogitsDir, evidence, exactControl, token), quantizationReport.ProductionGraph);
                    if (selected != null)
                    {
                        await RecordMeasuredCalibrationNormalizationAsync(quantizationReport, selected, modelBenchDir, ct);
                        if (IsLearnableBaselineRun(quant) && !baselineLearnedTruthExists && !providerTruthPersisted)
                        {
                            var verified = quantizationReport.SelectedBaselineRecipe
                                ?? throw new InvalidDataException("Selected baseline has no verified tensor recipe.");
                            var types = verified.Entries.ToDictionary(entry => entry.TensorName,
                                entry => NormalizeQuantName(entry.Type), StringComparer.Ordinal);
                            AnsiConsole.WriteLine($"Learning built-in baseline from qualified graph {verified.Sha256}.");
                            await PersistVerifiedBaselineTruthAsync(quant, new Dictionary<string, string>(), types,
                                types.Keys.ToList(), ct);
                        }

                        foreach (var stage in selected.StageMilliseconds)
                            stageMilliseconds[stage.Key] = stage.Value;
                        await PersistQuantizationRunAsync(quant, imatrixDefinitionId: null, startedUtc,
                            completedUtc: DateTime.UtcNow, succeeded: true, outputModelPath: null, error: null, ct);
                        trace?.SetOutcome(new { route = selected.StageMilliseconds.ContainsKey("selected_graph_evidence_reuse")
                            ? "selected-reuse" : selected.StageMilliseconds.ContainsKey("selected_graph_resumed_control")
                                ? "selected-resumed-control" : "selected-fresh", recipe = graph.Load.RecipeSha256,
                            bytes = graph.Layout.SerializedBytes, stages = stageMilliseconds });
                        return SampleProcessState.Completed;
                    }
                }

                if (planGraphBeforeConstruction)
                {
                    graphFallbackReason = quantizationReport?.SelectedGraph != null ? "selected-evaluation-declined" :
                        quantizationReport?.PreparedCalibratedRecipe != null ? "ordinary-graph-scoring" : "graph-construction-unavailable";
                    if (quantizationReport?.PreparedNativeMetadata == null)
                        await preparationLease.DisposeAsync();
                    long plannedBytes = capacityBudget > 0 && quantizationReport?.SelectedGraph is { } layout
                        ? layout.Layout.SerializedBytes : reservationBytes;
                    lease = await _scratchStorage.AcquireAsync(leaseKind, modelName, ct: ct,
                        reservationBytes: plannedBytes, capacityBudgetBytes: capacityBudget);
                    stageMilliseconds["scratch_fallback_queue_wait"] = lease.WaitMilliseconds;
                    benchmarkModelPath = lease.GgufPath;
                    var fallbackClock = Stopwatch.StartNew();
                    using (PipelineTrace.Begin("queue.cpu-fallback"))
                        await _cpuQuantLock.WaitAsync(ct);
                    stageMilliseconds["cpu_fallback_queue_wait"] = fallbackClock.Elapsed.TotalMilliseconds;
                    fallbackClock.Restart();
                    try
                    {
                        quantizationReport = await TryReconstructQualifiedFallbackAsync(quantizationReport, lease, ct)
                            ?? await RunLlamaQuantizeAsync(constructionInput, lease.GgufPath, quantToExecute,
                                temporaryCarrierOverrides: temporaryCarrierOverrides, logPath: lease.PrimaryLogPath, metadataWorkingDirectory: lease.LeaseDirectory, ct: ct);
                    }
                    finally
                    {
                        stageMilliseconds["quantization_fallback_with_preparation"] = fallbackClock.Elapsed.TotalMilliseconds;
                        _cpuQuantLock.Release();
                    }
                }

                if (quantizationReport?.CalibrationNormalization is { } artifactNormalization)
                {
                    modelName = artifactNormalization.DisplayName;
                }

                await lease.PublishForEvaluationAsync(ct);
                AnsiConsole.MarkupLine($"[yellow]Benchmarking:[/] {Markup.Escape(modelName)}");

                // Freeze the verified external map before taking measurement identity. The
                // placeholder owns recipe FKs only; it is not usable as measured evidence.
                if (preparedExternalBaseline?.HasPreparedLearningTruth == true && !providerTruthPersisted)
                {
                    await _benchmarker.EnsureUnmeasuredBenchmarkIdentityAsync(quant, ct);
                    await PersistLearnedBaselineTensorMapFromPreparedAsync(quant, preparedExternalBaseline, ct);
                }

                var benchmarkClock = Stopwatch.StartNew();
                var benchmarkResult = await _benchmarker.RunAllBenchmarksAsync(
                    quantConfig: quant,
                    modelPath: benchmarkModelPath,
                    benchDir: modelBenchDir,
                    klLogitsDir: baseLogitsDir,
                    saveLogits: false,
                    domainsOverride: new[] { "general" },
                    allowIndependentGpuTopology: allowIndependentGpuTopology,
                    forceRebenchmark: forceBaselineRelearn);
                await RecordMeasuredCalibrationNormalizationAsync(quantizationReport, benchmarkResult, modelBenchDir, ct);
                if (quantizationReport?.SourcePreservationFootprint is { } sourceFootprint)
                {
                    var resourceReceipt = SourcePreservationResourceReceipt.FromMeasurement(benchmarkResult, sourceFootprint);
                    await BenchmarkEvidenceService.AtomicWriteAsync(
                        Path.Combine(modelBenchDir, SourcePreservationResourceReceipt.FileName), resourceReceipt, ct);
                }

                if (quantizationReport?.ConstructionIdentity is { } verifiedConstruction &&
                    benchmarkResult.Evidence?.ModelSha256 is { Length: 64 } measuredArtifact)
                {
                    await BenchmarkEvidenceService.AtomicWriteAsync(lease.PrimaryLogPath + ".native-invocation.json",
                        new { Construction = verifiedConstruction, StandaloneArtifactSha256 = measuredArtifact,
                            Invocation = quantizationReport.NativeInvocation }, ct);
                }

                if (quantizationReport?.StandaloneIdentity is { } graphIdentity)
                {
                    if (benchmarkResult.Evidence?.ModelSha256 != graphIdentity.ArtifactSha256)
                        throw new InvalidDataException("Measured GGUF differs from the finalized graph reconstruction.");
                    await BenchmarkEvidenceService.AtomicWriteAsync(
                        Path.Combine(modelBenchDir, StandaloneTensorIdentity.FileName), graphIdentity, ct);
                }

                if (preparedExternalBaseline?.ConstructionIdentity is string identity &&
                    benchmarkResult.Evidence is { } evidence &&
                    quantizationReport?.CalibrationNormalization == null)
                {
                    var emitted = evidence.SelectedGraph is { } observedGraph
                        ? _tensorInventory?.ReadRecipe(observedGraph.RecipeSha256)?.Entries.ToDictionary(t => t.TensorName, t => t.Type)
                        : (await _ggufMetadataReader.ReadAsync(benchmarkModelPath, modelBenchDir, ct,
                            fingerprintProtectedPayloads: false, reuseUnchangedDirectory: true)).TensorTypes;
                    if (emitted != null && NativeTensorPolicyPlanner.FindDifferences(preparedExternalBaseline.NormalizedOverrides, emitted).Length == 0)
                    {
                        var receipt = new MeasuredExternalRecipe(quant.BaseQuant.CanonicalKey, evidence.IdentityHash);
                        await BenchmarkEvidenceService.AtomicWriteAsync(ExternalMeasurementReceiptPath(identity), receipt, ct);
                        _measuredExternalRecipes[identity] = receipt;
                    }
                }

                stageMilliseconds["benchmark_with_identity_and_persistence"] = benchmarkClock.Elapsed.TotalMilliseconds;
                foreach (var item in benchmarkResult.StageMilliseconds)
                    stageMilliseconds[item.Key] = item.Value;

                if (IsLearnableBaselineRun(quant))
                {
                    if (preparedExternalBaseline?.HasPreparedLearningTruth != true &&
                        (!baselineLearnedTruthExists || forceBaselineRelearn))
                        await LearnAndPersistBaselineTensorMapAsync(quant, benchmarkModelPath, quantizationReport, ct);
                }

                await PersistQuantizationRunAsync(
                    quant: quant,
                    imatrixDefinitionId: null,
                    startedUtc: startedUtc,
                    completedUtc: DateTime.UtcNow,
                    succeeded: true,
                    outputModelPath: benchmarkModelPath,
                    error: null,
                    ct: ct);

                if (trace != null)
                {
                    if (!planGraphBeforeConstruction)
                        graphFallbackReason = pureExternalBaseline ? "ordinary-provider-normalization" :
                            forceBaselineRelearn ? "forced-baseline-relearn" : "graph-route-disabled-or-ineligible";
                    trace.SetOutcome(new { route = "ordinary", bytes = benchmarkResult.ModelSizeBytes,
                        graphFallback = planGraphBeforeConstruction, reason = graphFallbackReason,
                        artifact = quantizationReport?.StandaloneIdentity != null ? "graph-standalone" : "native-standalone",
                        stages = stageMilliseconds });
                }
                return SampleProcessState.Completed;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                trace?.SetOutcome(new { route = "failed", reason = ex.GetType().Name,
                    cause = ex.InnerException?.GetType().Name });
                try
                {
                    await PersistQuantizationRunAsync(
                        quant: quant,
                        imatrixDefinitionId: null,
                        startedUtc: startedUtc,
                        completedUtc: DateTime.UtcNow,
                        succeeded: false,
                        outputModelPath: benchmarkModelPath,
                        error: ex.ToString(),
                        ct: ct);
                }
                catch
                {
                }

                throw;
            }
            finally
            {
                stageMilliseconds["processing_total"] = (DateTime.UtcNow - startedUtc).TotalMilliseconds;
                try
                {
                    await BenchmarkEvidenceService.AtomicWriteAsync(lease.PrimaryLogPath + ".stages.json", new
                    {
                        SchemaVersion = 1, Model = modelName, LeaseId = lease.LeaseId,
                        LeaseKind = lease.Kind.ToString(),
                        PreparationLeaseId = planGraphBeforeConstruction ? preparationLease.LeaseId : (Guid?)null,
                        StageMilliseconds = stageMilliseconds
                    });
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
                finally
                {
                    if (!ReferenceEquals(lease, preparationLease))
                        await lease.DisposeAsync();
                }
            }
        }
        finally
        {
            await TryCleanupExternalBaselineDownloadArtifactsAsync(
                disposableExternalBaselinePath,
                "after digestion and benchmarking");
        }
    }

    private bool ShouldDownloadExternalBaselineInsteadOfQuantizing(HybridQuant quant)
        => quant.BaseQuant.IsExternalRepositoryBaseline && quant.Tensors.Count == 0;

    private static bool ShouldForceBaselineRelearn(BaselineQuants baseline)
    {
        if (Config.Current.Learning.ForceRelearnArchitectureFamily)
            return true;

        if (baseline.IsExternalRepositoryBaseline)
            return Config.GetResolvedCustomBaseline(baseline.CanonicalKey)?.ForceRelearn == true;

        return (Config.Current.Learning.ForceRelearnStandardBaselines ?? [])
            .Where(x => !string.IsNullOrWhiteSpace(x))
            .Select(x => BaselineQuants.ResolveBuiltInStandardBaseline(x.Trim()))
            .Any(x => x?.UniqueId == baseline.UniqueId);
    }

    private async Task<string> GetEffectiveInputModelPathAsync(
        HybridQuant quant,
        bool forceRefresh,
        bool baselineLearnedTruthExists,
        CancellationToken ct)
    {
        string basePath = await EnsureBaseModelFileAsync();
        if (!quant.BaseQuant.IsExternalRepositoryBaseline)
            return basePath;

        // The conventional learning path downloads a pure external baseline.
        // Continuations, isolation and hybrids always rebuild from the native GGUF.
        if (quant.Tensors.Count > 0)
            return basePath;

        if (!forceRefresh && baselineLearnedTruthExists)
            return basePath;

        string externalPath = GetExternalBaselineCachePath(quant.BaseQuant);
        try
        {
            await _huggingFaceBaselineService.DownloadBaselineAsync(quant.BaseQuant, externalPath, forceRefresh, ct);
            await ValidateExternalBaselineTensorParityOrThrow(basePath, externalPath);
            return externalPath;
        }
        catch
        {
            await TryCleanupExternalBaselineDownloadArtifactsAsync(
                externalPath,
                "after failed download/validation");

            throw;
        }
    }

    private string GetExternalBaselineCachePath(BaselineQuants baseline)
    {
        string root = _paths.ExternalBaselinesDir;
        Directory.CreateDirectory(root);
        return _paths.GetExternalBaselineDurablePath(baseline);
    }

    private async Task<ExternalBaselineTensorParityResult> ValidateExternalBaselineTensorParityOrThrow(
        string baseModelPath,
        string externalBaselinePath)
    {
        var baseMeta = await ReadExternalParitySourceAsync(baseModelPath, Path.GetDirectoryName(externalBaselinePath)!,
            RunCancellation.Token);
        var externalMeta =
            await ReadTensorMetadataFromGgufAsync(externalBaselinePath, Path.GetDirectoryName(externalBaselinePath)!);

        return ExternalBaselineTensorParity.ValidateOrThrow(baseMeta, externalMeta,
            Config.Current.Discovery.ExactSourceComponentTensorNames);
    }

    private Task<GgufTensorReadResult> ReadExternalParitySourceAsync(string path, string work, CancellationToken ct) =>
        _ggufMetadataReader.ReadAsync(path, work, ct, freezeFormats: Config.FreezeFormats,
            freezeTensorNames: Config.FreezeTensorNames, fingerprintProtectedPayloads: false, readProtectedOptions: true,
            reuseUnchangedDirectory: true);

    private sealed record ProviderDecision(string Contract, bool Duplicate);

    private string DecisionPath(BaselineQuants baseline) => Path.Combine(
        _paths.GetBenchmarkDir(GenerateHybridName(HybridQuant.CreatePureBaseline(baseline))), "provider-decision.json");

    private async Task<string?> ProviderContractAsync(BaselineQuants baseline, CancellationToken ct)
    {
        if (!baseline.IsExternalRepositoryBaseline) return null;
        var spec = Config.GetResolvedCustomBaseline(baseline.CanonicalKey);
        if (spec?.Revision is not { Length: 40 } revision || !revision.All(Uri.IsHexDigit)) return null;
        var binary = Path.Combine(Cache.LlamaBin!, OperatingSystem.IsWindows() ? "llama-quantize.exe" : "llama-quantize");
        return BenchmarkEvidenceService.HashJson(new
        {
            Version = 1, spec.RepoId, spec.Revision, spec.SourceFileName, spec.ShardFiles,
            baseline.CanonicalKey, baseline.QuantizeBaseArgumentName, baseline.RequiresImatrix,
            Cache.CurrentModelId, Cache.CurrentTensorGroupProfileFingerprintHash, Cache.ActiveImatrixIdentityHash,
            Config.FreezeTensorNames, Config.FreezeFormats, Config.Current.Source.StrictExternalFreezeFormats,
            Threads = _quantThreadsPerProcess,
            Encoder = await BenchmarkEvidenceService.ToolchainHashAtPathAsync(binary, ct, exactFileIdentity: true)
        });
    }

    private async Task<bool?> PriorProviderDecisionAsync(BaselineQuants baseline, CancellationToken ct)
    {
        if (!baseline.IsExternalRepositoryBaseline || !File.Exists(DecisionPath(baseline))) return null;
        try
        {
            var decision = JsonSerializer.Deserialize<ProviderDecision>(await File.ReadAllTextAsync(DecisionPath(baseline), ct));
            if (decision?.Contract is { Length: 64 } key &&
                key == await ProviderContractAsync(baseline, ct)) return decision.Duplicate;
        }
        catch (JsonException) { }
        return null;
    }

    private async Task RecordProviderDecisionAsync(BaselineQuants baseline, bool duplicate, CancellationToken ct)
    {
        if (await ProviderContractAsync(baseline, ct) is string contract)
            await BenchmarkEvidenceService.AtomicWriteAsync(DecisionPath(baseline), new ProviderDecision(contract, duplicate), ct);
    }

    private async Task<bool> HasLearnedTruthForBaselineAsync(BaselineQuants baseline, CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (baseline.UniqueId == BaselineQuants.NativeSourceUniqueId)
            return await HasNativeSourceLearnedTruthAsync(ct);

        if (baseline.IsExternalRepositoryBaseline &&
            Config.GetResolvedCustomBaseline(baseline.CanonicalKey)?.Revision is { Length: 40 } revision &&
            revision.All(Uri.IsHexDigit) && await PriorProviderDecisionAsync(baseline, ct) != false)
            return false;

        if (string.IsNullOrWhiteSpace(Cache.CurrentModelId))
            return false;

        await using var db = new MagicQuantContext();
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var baselineDefinition = await BaselineDefinitionResolver.ResolveRequiredDefinitionAsync(db, baseline, ct);

        var query = db.LearnedBaselineTensorQuants
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinition.Id);

        if (baseline.DefaultTensorScheme != null)
            query = query.Where(x => x.TensorWeightSchemeId == baseline.DefaultTensorScheme.UniqueId);

        return await query.AnyAsync(ct);
    }

    private async Task<PreparedExternalBaselineBuild?> PrepareExternalBaselineRebuildAsync(
        HybridQuant quant,
        string downloadedExternalBaselinePath,
        string logPath,
        string metadataWorkingDirectory,
        bool forceBaselineRelearn,
        CancellationToken ct,
        ExternalBaselineTensorParityResult? pinnedParity)
    {
        if (!quant.BaseQuant.IsExternalRepositoryBaseline)
            throw new InvalidOperationException(
                "PrepareExternalBaselineRebuildAsync was called for a non-external baseline.");

        string nativeBasePath = await EnsureBaseModelFileAsync();
        bool canReuseLearnedTruth = !forceBaselineRelearn && await HasLearnedTruthForBaselineAsync(quant.BaseQuant, ct);

        if (canReuseLearnedTruth)
        {
            var blanket = TryLoadAllLearnedTensorMappings(
                canonicalBaselineKey: quant.BaseQuant.CanonicalKey,
                preferredSourceScheme: quant.BaseQuant.DefaultTensorScheme,
                allowDominantFallback: false);

            if (blanket.Count == 0)
                throw new InvalidOperationException(
                    $"Custom baseline '{quant.BaseQuant.Names[0]}' was marked as already learned, but no blanket learned tensor mapping could be loaded.");

            return new PreparedExternalBaselineBuild
            {
                NativeSourcePath = nativeBasePath,
                NormalizedOverrides = blanket,
                HasPreparedLearningTruth = false
            };
        }


        var parity = pinnedParity ?? await ValidateExternalBaselineTensorParityOrThrow(nativeBasePath, downloadedExternalBaselinePath);

        var ggufMetadata = parity.ExternalMetadata;
        if (ExcludeOneBit(quant.BaseQuant, ggufMetadata.TensorTypes.Values)) return null;
        var ggufTruth = ggufMetadata.TensorTypes
            .ToDictionary(x => x.Key, x => NormalizeQuantName(x.Value), StringComparer.Ordinal);

        if (ggufTruth.Count == 0)
            throw new InvalidOperationException(
                $"Downloaded external baseline '{quant.BaseQuant.Names[0]}' produced no readable GGUF tensor truth.");

        var truth = ggufTruth.ToDictionary(
            x => x.Key,
            x => new LearnedTensorTruth(x.Key, x.Value, LearningSource.GgufOnly),
            StringComparer.Ordinal);

        foreach (var (split, fused) in parity.ProjectedProviderTensors)
            truth[split] = new LearnedTensorTruth(split, ggufTruth[fused], LearningSource.GgufOnly);
        foreach (string fused in parity.ProjectedProviderTensors.Values.Distinct(StringComparer.Ordinal))
            truth.Remove(fused);

        foreach (string extra in parity.IgnoredProviderCompanions)
            truth.Remove(extra);

        var providerAssignments = truth.ToDictionary(entry => entry.Key,
            entry => NativePrecisionNormalization.NormalizeLearnedFinalQuantTypeForApplication(entry.Value.FinalQuantType),
            StringComparer.Ordinal);

        foreach (var (name, tensor) in parity.NativeMetadata.ProtectedTensors)
            truth[name] = new LearnedTensorTruth(name, NormalizeQuantName(tensor.Scheme), LearningSource.InheritedFromNative);

        foreach (string tensorName in parity.InheritedOptionalTensorNames)
        {
            if (!parity.NativeMetadata.TensorTypes.TryGetValue(tensorName, out string? nativeType) ||
                string.IsNullOrWhiteSpace(nativeType))
            {
                throw new InvalidOperationException(
                    $"Native source did not provide tensor type metadata for omitted optional MTP tensor '{tensorName}'.");
            }

            truth[tensorName] = new LearnedTensorTruth(
                tensorName,
                NormalizeQuantName(nativeType),
                LearningSource.InheritedFromNative);
        }

        if (parity.InheritedOptionalTensorNames.Count > 0)
        {
            AnsiConsole.MarkupLine(
                $"[yellow]External baseline omits {parity.OmittedNextnLayerCount:N0} declared optional NextN/MTP layer(s) " +
                $"({parity.InheritedOptionalTensorNames.Count:N0} tensors).[/] " +
                "The normalized rebuild will inherit those optional tensors from the native source; model-trunk parity remains strict.");
        }

        truth = truth
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .ToDictionary(x => x.Key, x => x.Value, StringComparer.Ordinal);

        var verification = new TensorTruthVerificationResult
        {
            TruthByTensor = truth
        };
        var audit = _tensorGroupingAuditService.Audit(truth.Keys.ToList(), truth);

        if (audit.HasFatalIssues)
        {
            var diagnosticPath = await _tensorLearningDiagnosticWriter.WriteFailureAsync(
                baselineName: quant.BaseQuant.Names[0],
                schemeName: quant.BaseQuant.DefaultTensorScheme?.Names[0] ?? "external",
                sourceKind: quant.BaseQuant.SourceKind.ToString(),
                sourceRepository: quant.BaseQuant.SourceRepository,
                sourceFileName: quant.BaseQuant.SourceFileName,
                truthByTensor: truth,
                audit: audit,
                verification: verification,
                ct: ct);

            AnsiConsole.MarkupLine(
                $"[red]Tensor group learning failed.[/] See diagnostic log: [yellow]{Markup.Escape(diagnosticPath)}[/]");
            throw new InvalidOperationException(
                $"Strict tensor-group learning validation failed for external baseline '{quant.BaseQuant.Names[0]}' " +
                $"from '{quant.BaseQuant.SourceRepository}/{quant.BaseQuant.SourceFileName}'. " +
                $"No normalized rebuilt baseline was produced and no learned tensor mappings were persisted. " +
                $"Diagnostic log: {diagnosticPath}");
        }

        var normalizedOverrides = truth.ToDictionary(
            x => x.Key,
            x => parity.NativeMetadata.ProtectedTensors.TryGetValue(x.Key, out var sourceTensor)
                ? sourceTensor.Scheme
                : NativePrecisionNormalization.NormalizeLearnedFinalQuantTypeForApplication(x.Value.FinalQuantType),
            StringComparer.Ordinal);

        var recipePlans = await ResolveExternalRecipePlansAsync(nativeBasePath, quant, parity.NativeMetadata,
            normalizedOverrides, providerAssignments, audit.GroupedByTensor, ct);
        bool competitive = IsCompetitiveExternalRecipe(quant.BaseQuant);
        var effective = competitive ? recipePlans.Competitive : recipePlans.Preserved;
        if (ExcludeOneBit(quant.BaseQuant, effective.Select(x => x.Effective.Format))) return null;
        foreach (var decision in effective)
        {
            normalizedOverrides[decision.Name] = decision.Effective.Format;
            truth[decision.Name] = new LearnedTensorTruth(decision.Name, decision.Effective.Format,
                decision.PreservesNative ? LearningSource.InheritedFromNative : LearningSource.GgufOnly);
        }

        string normalizationPath = logPath + ".provider-recipe-normalization.json";
        // The plan cache key includes the pinned provider, source, actual calibration,
        // encoder, threads, grouping and preservation inputs. The older sidecar
        // alone cannot establish these. Never promote an existing mismatched receipt.
        if (!forceBaselineRelearn && pinnedParity != null && !File.Exists(DecisionPath(quant.BaseQuant)) &&
            File.Exists(normalizationPath) && await ProviderContractAsync(quant.BaseQuant, ct) is string contract)
        {
            var duplicate = competitive && recipePlans.IdenticalEffectiveMap;
            var learned = duplicate ? null : TryLoadAllLearnedTensorMappings(quant.BaseQuant.CanonicalKey,
                quant.BaseQuant.DefaultTensorScheme, allowDominantFallback: false);
            var recovered = HistoricalProviderDecision.Resolve(
                await File.ReadAllTextAsync(normalizationPath, ct), ggufTruth, recipePlans, competitive, learned);
            if (recovered.HasValue)
            {
                if (!duplicate) // Duplicate publication belongs to the caller.
                    await BenchmarkEvidenceService.AtomicWriteAsync(DecisionPath(quant.BaseQuant),
                        new ProviderDecision(contract, false), ct);
                PipelineTrace.Event("provider.recovered-decision", new { quant.BaseQuant.CanonicalKey, duplicate });
                return new PreparedExternalBaselineBuild
                {
                    NativeSourcePath = nativeBasePath,
                    NormalizedOverrides = normalizedOverrides,
                    DuplicateCompetitiveRecipe = duplicate,
                    LearningTruthPersisted = !duplicate
                };
            }
        }

        string truthOrigin = pinnedParity != null ? "pinned directory" : "downloaded artifact";
        AnsiConsole.MarkupLine(
            $"[cyan]Learning external baseline truth from {truthOrigin}:[/] {Markup.Escape(quant.BaseQuant.Names[0])}");
        if (recipePlans.Preserved.Count != 0 || parity.NativeMetadata.ProtectedTensors.Count != 0 ||
            parity.InheritedOptionalTensorNames.Count != 0 || parity.IgnoredProviderCompanions.Count != 0 ||
            parity.ProjectedProviderTensors.Count != 0)
            await BenchmarkEvidenceService.AtomicWriteAsync(logPath + ".provider-recipe-normalization.json", new
            {
                ProviderTensorTypes = ggufTruth,
                NormalizedTensorTypes = normalizedOverrides,
                SourceRelativePlans = recipePlans,
                parity.InheritedProtectedCompanions,
                parity.InheritedFixedComponents,
                parity.IgnoredProviderCompanions,
                parity.ProjectedProviderTensors,
                parity.InheritedOptionalTensorNames,
            }, ct);

        if (competitive && recipePlans.IdenticalEffectiveMap)
        {
            return new PreparedExternalBaselineBuild
            {
                NativeSourcePath = nativeBasePath,
                NormalizedOverrides = normalizedOverrides,
                DuplicateCompetitiveRecipe = true,
            };
        }

        if (normalizedOverrides.Values.Any(string.IsNullOrWhiteSpace))
            throw new InvalidOperationException(
                $"External baseline '{quant.BaseQuant.Names[0]}' produced one or more empty normalized tensor scheme names.");

        if (pinnedParity == null && Config.Current.RequiresVerifiedComponentFootprints &&
            IsPathInsideExternalBaselineCacheRoot(downloadedExternalBaselinePath))
        {
            await TryCleanupExternalBaselineDownloadArtifactsAsync(downloadedExternalBaselinePath,
                "after tensor-map validation and before the component-aware rebuild");
        }

        string constructionIdentity = competitive
            ? recipePlans.CompetitiveConstructionIdentity : recipePlans.PreservedConstructionIdentity;
        var prepared = new PreparedExternalBaselineBuild
        {
            NativeSourcePath = nativeBasePath,
            NormalizedOverrides = normalizedOverrides,
            TruthByTensor = truth,
            GroupedByTensor = audit.GroupedByTensor,
            AllTensorNamesInDownloadedArtifact = truth.Keys.ToList(),
            AmbiguousGroupingRows = audit.Ambiguous,
            UnresolvedTensorNames = audit.IllegalUnresolved.Select(x => x.TensorName).ToList(),
            BaseQuantExceptionRows = audit.BaseQuantExceptions,
            Verification = verification,
            HasPreparedLearningTruth = true,
            ConstructionIdentity = constructionIdentity,
        };

        return prepared;
    }

    private async Task<bool> TryReusePreparedExternalBaselineAsync(
        HybridQuant quant, PreparedExternalBaselineBuild prepared, string benchmarkDirectory,
        string baseLogitsDirectory, bool allowIndependentGpuTopology, CancellationToken ct)
    {
        if (prepared.ConstructionIdentity is not { } constructionIdentity)
            return false;

        var existing = await ReadExternalMeasurementReceiptAsync(constructionIdentity, ct);
        var measuredBaseline = existing == null ? null : BaselineQuants.GetAllRecognizedBaselines()
            .FirstOrDefault(baseline => baseline.CanonicalKey == existing.CanonicalKey);
        if (existing == null || measuredBaseline == null || measuredBaseline.CanonicalKey == quant.BaseQuant.CanonicalKey)
            return false;

        await _benchmarker.EnsureUnmeasuredBenchmarkIdentityAsync(quant, ct);
        await PersistLearnedBaselineTensorMapFromPreparedAsync(quant, prepared, ct);
        prepared.LearningTruthPersisted = true;
        return await _benchmarker.TryReuseEquivalentMeasurementAsync(HybridQuant.CreatePureBaseline(measuredBaseline),
            existing.Evidence, quant, benchmarkDirectory, baseLogitsDirectory, allowIndependentGpuTopology, ct);
    }

    private string ExternalMeasurementReceiptPath(string identity) =>
        Path.Combine(_paths.BenchDir, "_external-equivalent", identity + ".json");

    private async Task<MeasuredExternalRecipe?> ReadExternalMeasurementReceiptAsync(string identity, CancellationToken ct)
    {
        if (_measuredExternalRecipes.TryGetValue(identity, out var receipt))
            return receipt;
        try
        {
            string path = ExternalMeasurementReceiptPath(identity);
            return File.Exists(path)
                ? JsonSerializer.Deserialize<MeasuredExternalRecipe>(await File.ReadAllTextAsync(path, ct))
                : null;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    internal sealed record SourceRelativeExternalRecipePlans(
        IReadOnlyList<SourceRelativeRecipePolicy.Decision> Preserved,
        IReadOnlyList<SourceRelativeRecipePolicy.Decision> Competitive,
        string PreservedConstructionIdentity,
        string CompetitiveConstructionIdentity)
    {
        public bool IdenticalEffectiveMap => PreservedConstructionIdentity == CompetitiveConstructionIdentity;
    }

    private async Task<SourceRelativeExternalRecipePlans> ResolveExternalRecipePlansAsync(
        string sourcePath, HybridQuant quant, GgufTensorReadResult metadata, IReadOnlyDictionary<string, string> preserved,
        IReadOnlyDictionary<string, string> provider, IReadOnlyDictionary<string, TensorGroupingResult> grouping,
        CancellationToken ct)
    {
        string binary = Path.Combine(Cache.LlamaBin!,
            RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "llama-quantize.exe" : "llama-quantize");
        string policy = quant.BaseQuant.QuantizeBaseArgumentName;
        string toolchain = await BenchmarkEvidenceService.ToolchainHashAtPathAsync(binary, ct, exactFileIdentity: true);
        var spec = Config.GetResolvedCustomBaseline(quant.BaseQuant.CanonicalKey);
        var physicalSource = await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(sourcePath, ct);
        var inputs = new
        {
            Source = MtpSourceMigration.For(physicalSource)?.Previous ?? physicalSource,
            Calibration = ShouldApplyImatrix(quant) ? Cache.ActiveImatrixIdentityHash : null,
            toolchain, policy, Threads = _quantThreadsPerProcess,
            spec?.RepoId, spec?.Revision, spec?.SourceFileName, spec?.ShardFiles,
            Config.FreezeTensorNames, Config.FreezeFormats, Config.Current.Source.StrictExternalFreezeFormats,
            Cache.CurrentTensorGroupProfileFingerprintHash, metadata.EncodingLayouts,
            Protected = metadata.ProtectedTensors.Keys.Order(StringComparer.Ordinal),
            Groups = grouping.OrderBy(x => x.Key, StringComparer.Ordinal).Select(x => new { x.Key, x.Value.PrimaryGroup?.Name }),
            Provider = provider.OrderBy(x => x.Key, StringComparer.Ordinal),
            Preserved = preserved.OrderBy(x => x.Key, StringComparer.Ordinal)
        };
        return await DerivedEvidenceCache.GetAsync("provider-plans-v1", inputs, ComputeAsync, ct);

        async Task<SourceRelativeExternalRecipePlans> ComputeAsync()
        {
            var companions = metadata.TensorNames.ToDictionary(name => name,
                name => SourceRelativeRecipePolicy.CompanionNames(metadata, name), StringComparer.Ordinal);
            var owners = companions.SelectMany(pair => pair.Value.Select(name => (Name: name, Owner: pair.Key)))
                .ToDictionary(pair => pair.Name, pair => pair.Owner, StringComparer.Ordinal);
            var strictNames = Config.FreezeTensorNames.ToHashSet(StringComparer.Ordinal);
            var competitiveRequests = new Dictionary<string, string>(preserved, StringComparer.Ordinal);
            var protections = new Dictionary<string, SourceRelativeRecipePolicy.Preservation>(StringComparer.Ordinal);
            var unavailable = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (string name in metadata.TensorNames)
            {
                string source = metadata.TensorTypes[name];
                bool protectedTensor = metadata.ProtectedTensors.ContainsKey(name);
                bool strict = strictNames.Contains(name) || owners.ContainsKey(name) ||
                              (protectedTensor && Config.Current.Source.StrictExternalFreezeFormats);
                var protection = strict
                    ? SourceRelativeRecipePolicy.Preservation.Strict
                    : protectedTensor ? SourceRelativeRecipePolicy.Preservation.Competitive : SourceRelativeRecipePolicy.Preservation.Mutable;
                protections.Add(name, protection);
                if (strict || !provider.TryGetValue(name, out string? target) || target == source)
                    continue;

                var blocker = SourceRelativeRecipePolicy.NativeConversionBlocker(metadata, name, target);
                if (blocker != null)
                {
                    unavailable.Add(name, blocker);
                    competitiveRequests[name] = source;
                    continue;
                }
                if (protection == SourceRelativeRecipePolicy.Preservation.Competitive &&
                    SourceRelativeRecipePolicy.CanReleaseFormatFreeze(metadata, name, target, strictNames))
                    competitiveRequests[name] = target;
            }

            async Task<NativeTensorPolicyPlanner.Plan> ReadPlanAsync(IReadOnlyDictionary<string, string> requests)
            {
                var options = new List<string>();
                foreach (var (name, scheme) in requests.OrderBy(entry => entry.Key, StringComparer.Ordinal))
                {
                    string safeScheme = protections[name] == SourceRelativeRecipePolicy.Preservation.Strict ||
                                        unavailable.ContainsKey(name) ? metadata.TensorTypes[name] : scheme;
                    options.AddRange(["--tensor-type", $"^{System.Text.RegularExpressions.Regex.Escape(name)}$={safeScheme}"]);
                }
                if (ShouldApplyImatrix(quant))
                    options.AddRange(["--imatrix", _imatrixService.GetActiveImatrixPath()]);
                return await NativeTensorPolicyPlanner.ResolvePlanAsync(binary, sourcePath, policy, options,
                    metadata.TensorTypes, metadataDirectory: null, ct);
            }

            IReadOnlyList<SourceRelativeRecipePolicy.Decision> Resolve(NativeTensorPolicyPlanner.Plan native, bool competitive)
            {
                var missing = NativeTensorPolicyPlanner.ResolveMissingCalibrationPreservation(native, metadata.TensorTypes, policy);
                var proposals = metadata.TensorNames.Select(name =>
                {
                    string original = metadata.TensorTypes[name];
                    string target = native.Types[name];
                    string request = provider.GetValueOrDefault(name, original);
                    long originalBytes = metadata.TensorPayloadBytes[name];
                    string owner = owners.GetValueOrDefault(name, name);
                    string group = grouping.GetValueOrDefault(owner)?.PrimaryGroup?.Name ?? owner;
                    long? targetBytes = target == original
                        ? originalBytes
                        : SourceRelativeRecipePolicy.ProjectEncodedBytes(metadata, name, target);
                    return new SourceRelativeRecipePolicy.Proposal(name, group, protections[name],
                        new(original, SourceRelativeRecipePolicy.NominalBits(original), originalBytes),
                        request, SourceRelativeRecipePolicy.NominalBits(request),
                        targetBytes is long bytes ? new(target, SourceRelativeRecipePolicy.NominalBits(target), bytes) : null,
                        missing.ContainsKey(name) ? "native-calibration-unavailable" : unavailable.GetValueOrDefault(name));
                });
                return SourceRelativeRecipePolicy.Resolve(proposals, competitive);
            }

            var preservedNative = await ReadPlanAsync(preserved);
            var competitiveNative = competitiveRequests.All(pair => pair.Value == preserved[pair.Key])
                ? preservedNative : await ReadPlanAsync(competitiveRequests);
            var preservedDecisions = Resolve(preservedNative, competitive: false);
            var competitiveDecisions = Resolve(competitiveNative, competitive: true);
            string Identity(IReadOnlyList<SourceRelativeRecipePolicy.Decision> decisions) =>
                BenchmarkEvidenceService.HashJson(new
                {
                    Policy = "source-relative-recipe-v1",
                    Source = Cache.CurrentModelId,
                    Calibration = ShouldApplyImatrix(quant) ? Cache.ActiveImatrixIdentityHash : null,
                    Toolchain = toolchain,
                    Threads = _quantThreadsPerProcess,
                    QuantizerPolicy = policy,
                    Map = decisions.Select(decision => new
                    {
                        decision.Name, decision.Effective.Format, decision.Effective.EncodedBytes, decision.PreservesNative
                    }),
                });
            return new(preservedDecisions, competitiveDecisions, Identity(preservedDecisions), Identity(competitiveDecisions));
        }
    }

    private async Task PersistLearnedBaselineTensorMapFromPreparedAsync(
        HybridQuant quant,
        PreparedExternalBaselineBuild prepared,
        CancellationToken ct)
    {
        if (!IsLearnableBaselineRun(quant) || !prepared.HasPreparedLearningTruth || prepared.TruthByTensor == null ||
            prepared.GroupedByTensor == null)
            return;

        var tensorScheme = quant.BaseQuant.DefaultTensorScheme!;
        var verification = prepared.Verification ?? new TensorTruthVerificationResult
        { TruthByTensor = prepared.TruthByTensor };
        var audit = new TensorGroupingAuditResult
        {
            GroupedByTensor = prepared.GroupedByTensor,
            Ambiguous = prepared.AmbiguousGroupingRows ?? [],
            IllegalUnresolved = (prepared.UnresolvedTensorNames ?? []).Select(x => new TensorGroupingAuditIssue
            {
                TensorName = x,
                IssueKind = "IllegalUnresolvedTensor"
            }).ToList(),
            BaseQuantExceptions = prepared.BaseQuantExceptionRows ?? []
        };

        if (audit.HasFatalIssues || verification.HasFatalIssues)
        {
            var diagnosticPath = await _tensorLearningDiagnosticWriter.WriteFailureAsync(
                baselineName: quant.BaseQuant.Names[0],
                schemeName: tensorScheme.Names[0],
                sourceKind: quant.BaseQuant.SourceKind.ToString(),
                sourceRepository: quant.BaseQuant.SourceRepository,
                sourceFileName: quant.BaseQuant.SourceFileName,
                truthByTensor: prepared.TruthByTensor,
                audit: audit,
                verification: verification,
                ct: ct);

            AnsiConsole.MarkupLine(
                $"[red]Tensor group learning failed.[/] See diagnostic log: [yellow]{Markup.Escape(diagnosticPath)}[/]");
            throw new InvalidOperationException(
                $"Strict tensor-group learning validation failed for external baseline '{quant.BaseQuant.Names[0]}' " +
                $"from '{quant.BaseQuant.SourceRepository}/{quant.BaseQuant.SourceFileName}'. " +
                $"Prepared external baseline learning truth was invalid. No learned tensor mappings were persisted. " +
                $"Diagnostic log: {diagnosticPath}");
        }

        await using var db = new MagicQuantContext();

        var scopedAiModelHashId = await ResolveCurrentScopedAiModelHashIdOrNullAsync(db, ct);
        if (scopedAiModelHashId == null)
            throw new InvalidOperationException(
                "Unable to persist learned mappings because scoped AiModelHash row was not found.");

        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var baselineDefinition = await BaselineDefinitionResolver.ResolveRequiredDefinitionAsync(db, quant.BaseQuant, ct);

        var combo = await db.TensorCombos
            .AsNoTracking()
            .FirstAsync(x => x.BaseQuant == quant.BaseQuant.UniqueId &&
                             x.Embeddings == 0 && x.LmHead == 0 && x.AttnQ == 0 && x.AttnKV == 0 &&
                             x.AttnOutput == 0 && x.FfnUpGate == 0 && x.FfnDown == 0 && x.MoeExperts == 0 &&
                             x.MoeRouter == 0, ct);

        var benchmarkAiModelHashId = scopedAiModelHashId.Value;
        var imatrixDefinitionId =
            await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, benchmarkAiModelHashId,
                createIfMissing: false, ct);

        var benchmarkId = await db.AiBenchmarks
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.AiModelHashId == benchmarkAiModelHashId &&
                        x.ImatrixDefinitionId == imatrixDefinitionId &&
                        x.TensorComboId == combo.Id)
            .OrderByDescending(x => x.Id)
            .Select(x => (Guid?)x.Id)
            .FirstOrDefaultAsync(ct);

        if (!benchmarkId.HasValue)
            throw new InvalidOperationException(
                $"Unable to persist learned mappings because no AiBenchmark exists for rebuilt baseline '{quant.BaseQuant.Names[0]}'.");

        var rows = prepared.TruthByTensor
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(kv =>
            {
                var match = prepared.GroupedByTensor[kv.Key];

                return new LearnedBaselineTensorQuant
                {
                    Id = Guid.NewGuid(),
                    AiBenchmarkId = benchmarkId.Value,
                    ArchitectureFamilyId = architectureFamilyId,
                    TensorGroupProfileId = tensorGroupProfileId,
                    BaselineQuantDefinitionId = baselineDefinition.Id,
                    TensorComboId = combo.Id,
                    AiModelHashId = scopedAiModelHashId.Value,
                    BaselineQuantId = quant.BaseQuant.UniqueId,
                    TensorWeightSchemeId = tensorScheme.UniqueId,
                    TensorGroupId = match.PrimaryGroup?.UniqueId ?? UnknownTensorGroupId,
                    BaselineCanonicalKey = quant.BaseQuant.CanonicalKey,
                    BaselineSourceKind = quant.BaseQuant.SourceKind,
                    BaselineSourceRepository = quant.BaseQuant.SourceRepository,
                    BaselineSourceFileName = quant.BaseQuant.SourceFileName,
                    TensorName = kv.Key,
                    FinalQuantType = kv.Value.FinalQuantType
                };
            })
            .ToList();

        if (rows.Count == 0)
            throw new InvalidOperationException(
                $"Prepared learning truth for baseline '{quant.BaseQuant.Names[0]}' produced no persistable rows.");

        await db.LearnedBaselineTensorQuants
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinition.Id &&
                        x.TensorWeightSchemeId == tensorScheme.UniqueId)
            .ExecuteDeleteAsync(ct);

        db.LearnedBaselineTensorQuants.AddRange(rows);
        await db.SaveChangesAsync(ct);
        await RecordProviderDecisionAsync(quant.BaseQuant, false, ct);

        await WriteLearningDiagnosticArtifactAsync(
            baselineName: quant.BaseQuant.Names[0],
            schemeName: tensorScheme.Names[0],
            truthByTensor: prepared.TruthByTensor,
            grouped: prepared.GroupedByTensor,
            allTensorNamesInModel: prepared.AllTensorNamesInDownloadedArtifact ?? prepared.TruthByTensor.Keys.ToList(),
            ambiguous: audit.Ambiguous,
            unresolved: prepared.UnresolvedTensorNames ?? new List<string>());

        AnsiConsole.MarkupLine(
            $"[green]Persisted rebuilt custom-baseline learning truth:[/] [cyan]{rows.Count:N0}[/] row(s) for [yellow]{Markup.Escape(quant.BaseQuant.Names[0])}[/].");
    }

    private async Task CleanupExternalBaselineDownloadArtifactsAsync(string? downloadedExternalBaselinePath)
    {
        if (string.IsNullOrWhiteSpace(downloadedExternalBaselinePath))
            return;

        string fullFile = Path.GetFullPath(downloadedExternalBaselinePath);
        string? root = Cache.ExternalBaselineCacheDirectory;

        if (string.IsNullOrWhiteSpace(root))
            throw new InvalidOperationException("External baseline cache root is not configured.");

        string fullRoot = Path.GetFullPath(root);
        if (!IsPathInside(fullFile, fullRoot))
        {
            throw new InvalidOperationException(
                $"Refusing to clean external baseline artifact outside configured cache root: {fullFile}");
        }

        string? stagingDir = Path.GetDirectoryName(fullFile);

        if (!string.IsNullOrWhiteSpace(stagingDir))
        {
            string fullStagingDir = Path.GetFullPath(stagingDir);

            if (IsPathInside(fullStagingDir, fullRoot) &&
                !string.Equals(fullStagingDir, fullRoot, StringComparison.OrdinalIgnoreCase) &&
                Directory.Exists(fullStagingDir))
            {
                await HardDeleteHelper.DeleteDirectoryIfExistsAsync(fullStagingDir);
                return;
            }
        }

        await HardDeleteHelper.DeleteFileIfExistsAsync(fullFile);
        await HardDeleteHelper.DeleteFileIfExistsAsync(fullFile + ".nativecheck");
        await HardDeleteHelper.DeleteFileIfExistsAsync(fullFile + ".externalcheck");
    }

    private async Task TryCleanupExternalBaselineDownloadArtifactsAsync(string? path, string reason)
    {
        if (string.IsNullOrWhiteSpace(path))
            return;

        try
        {
            await CleanupExternalBaselineDownloadArtifactsAsync(path);
            AnsiConsole.MarkupLine(
                $"[green]Cleaned disposable external baseline[/] [grey]({Markup.Escape(reason)}):[/] {Markup.Escape(path)}");
        }
        catch (Exception cleanupEx)
        {
            AnsiConsole.MarkupLine(
                $"[yellow]Warning:[/] failed to clean external baseline {Markup.Escape(reason)}: {Markup.Escape(cleanupEx.Message)}");
        }
    }

    private bool IsPathInsideExternalBaselineCacheRoot(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || string.IsNullOrWhiteSpace(Cache.ExternalBaselineCacheDirectory))
            return false;

        return IsPathInside(path, Cache.ExternalBaselineCacheDirectory);
    }

    private static bool IsPathInside(string childPath, string parentPath)
    {
        var child = Path.GetFullPath(childPath).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        var parent = Path.GetFullPath(parentPath).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        return child.StartsWith(parent + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
    }

    // ----------------------------------------------------------------
    // Benchmark/logit helpers
    // ----------------------------------------------------------------

    private string GetBaseLogitsDirectory() => _paths.GetBaseLogitsDirectory();

    private static TensorConfig BuildTensorLookup(HybridQuant quant)
    {
        return (TensorConfig)quant;
    }

    private static async Task<uint?> ResolveCurrentScopedAiModelHashIdOrNullAsync(MagicQuantContext db,
        CancellationToken ct)
    {
        return await ArchitectureFamilyService.ResolveScopedAiModelHashIdOrNullAsync(db, ct);
    }

    private static async Task<uint> ResolveCurrentScopedAiModelHashIdAsync(MagicQuantContext db, CancellationToken ct)
    {
        return await ArchitectureFamilyService.ResolveScopedAiModelHashIdAsync(db, ct);
    }

    private static async Task<uint?> ResolveCurrentExactAiModelHashIdOrNullAsync(MagicQuantContext db,
        CancellationToken ct)
    {
        return await ArchitectureFamilyService.ResolveExactCurrentAiModelHashIdOrNullAsync(db, ct);
    }

    private static async Task<uint> ResolveCurrentExactAiModelHashIdAsync(MagicQuantContext db, CancellationToken ct)
    {
        return await ArchitectureFamilyService.ResolveExactCurrentAiModelHashIdAsync(db, ct);
    }


    private async Task PersistQuantizationRunAsync(
        HybridQuant quant,
        int? imatrixDefinitionId,
        DateTime startedUtc,
        DateTime completedUtc,
        bool succeeded,
        string? outputModelPath,
        string? error,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(Cache.CurrentModelId))
            throw new InvalidOperationException("Cache.CurrentModelId is not set.");

        var lookup = BuildTensorLookup(quant);
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();

        await using var db = new MagicQuantContext();

        var aiModelHash = await db.AiModelHashes
            .FirstOrDefaultAsync(x => x.UniqueHash == Cache.CurrentModelId, ct);

        if (aiModelHash == null)
        {
            aiModelHash = new AiModelHash
            {
                UniqueHash = Cache.CurrentModelId
            };

            db.AiModelHashes.Add(aiModelHash);
            await db.SaveChangesAsync(ct);
        }

        uint persistenceAiModelHashId = aiModelHash.Id;

        var tensorCombo = await db.TensorCombos.FirstOrDefaultAsync(x =>
            x.BaseQuant == lookup.BaseQuant &&
            x.Embeddings == lookup.Embeddings &&
            x.LmHead == lookup.LmHead &&
            x.AttnQ == lookup.AttnQ &&
            x.AttnKV == lookup.AttnKV &&
            x.AttnOutput == lookup.AttnOutput &&
            x.FfnUpGate == lookup.FfnUpGate &&
            x.FfnDown == lookup.FfnDown &&
            x.MoeExperts == lookup.MoeExperts &&
            x.MoeRouter == lookup.MoeRouter, ct);

        if (tensorCombo == null)
        {
            tensorCombo = new TensorCombo(lookup);
            db.TensorCombos.Add(tensorCombo);
            await db.SaveChangesAsync(ct);
        }

        imatrixDefinitionId ??=
            await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, persistenceAiModelHashId,
                createIfMissing: true, ct);
        await ImatrixIdentityService.ValidateOwnershipAsync(db, persistenceAiModelHashId, imatrixDefinitionId, ct);

        Guid? aiBenchmarkId = await db.AiBenchmarks
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.AiModelHashId == persistenceAiModelHashId &&
                        x.ImatrixDefinitionId == imatrixDefinitionId &&
                        x.TensorComboId == tensorCombo.Id)
            .Select(x => (Guid?)x.Id)
            .FirstOrDefaultAsync(ct);

        var row = new QuantizationRun
        {
            Id = Guid.NewGuid(),
            ArchitectureFamilyId = architectureFamilyId,
            TensorGroupProfileId = tensorGroupProfileId,
            AiModelHashId = persistenceAiModelHashId,
            ImatrixDefinitionId = imatrixDefinitionId,
            TensorComboId = tensorCombo.Id,
            AiBenchmarkId = aiBenchmarkId,
            StartedUtc = startedUtc,
            CompletedUtc = completedUtc,
            DurationMs = Math.Max(0L, (long)(completedUtc - startedUtc).TotalMilliseconds),
            Succeeded = succeeded,
            Error = error,
            OutputModelPath = outputModelPath
        };

        db.QuantizationRuns.Add(row);
        await db.SaveChangesAsync(ct);
    }

    // ----------------------------------------------------------------
    // Base/native model helpers
    // ----------------------------------------------------------------

    public async Task<string> EnsureBaseModelAsync(bool deleteProcess = false)
    {
        string outputPath = await EnsureBaseModelFileAsync(deleteProcess);

        string typeStr = (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString();
        string benchPath = Path.Combine(_paths.BenchDir, typeStr);
        string logitsDir = Path.Combine(benchPath, "logits");

        AnsiConsole.MarkupLine($"[bold yellow]Benchmarking Base {Markup.Escape(typeStr)} (Saving Logits)...[/]");

        var baseModelQuant = new HybridQuant
        {
            BaseQuant = BaselineQuants.GetNativeQuant(),
            Tensors = new List<HybridTensor>()
        };

        await _benchmarker.RunAllBenchmarksAsync(
            quantConfig: baseModelQuant,
            modelPath: outputPath,
            benchDir: benchPath,
            klLogitsDir: logitsDir,
            saveLogits: true,
            domainsOverride: new[] { "general", "code", "math" }
        );

        return outputPath;
    }

    public Task<string> EnsureBaseModelFileAsync(bool deleteProcess = false)
        => new NativeModelConversionService(_paths, _python).EnsureAsync(deleteProcess);

    internal async Task<CompetitiveSourceReplay?> ReadCompetitiveReplayForExportAsync(HybridQuant quant, string artifact,
        IReadOnlyDictionary<string, string> tensorTypes, CancellationToken ct, MeasuredExportProof? verified = null, string[]? providers = null)
    {
        var keys = providers ?? quant.Tensors.Select(tensor => tensor.CandidateBaseline).Append(quant.BaseQuant)
            .Where(IsCompetitiveExternalRecipe).Select(baseline => baseline!.CanonicalKey)
            .Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
        if (keys.Length == 0)
            return null;

        string path = await EnsureBaseModelFileAsync();
        var source = await _ggufMetadataReader.ReadAsync(path, _paths.GgufDir, ct,
            freezeFormats: Config.FreezeFormats, freezeTensorNames: Config.FreezeTensorNames,
            fingerprintProtectedPayloads: false, readProtectedOptions: true, reuseUnchangedDirectory: true);
        if (verified != null && LinuxEvidenceFileStamp.Read(artifact) != verified.Stamp)
            throw new InvalidDataException("Export changed before competitive map generation.");
        var bytes = verified?.TensorBytes ?? (await _ggufMetadataReader.ReadAsync(artifact, Path.GetDirectoryName(artifact)!, ct,
            fingerprintProtectedPayloads: false)).TensorPayloadBytes;
        var exact = Config.FreezeTensorNames.ToHashSet(StringComparer.Ordinal);
        var changes = new Dictionary<string, CompetitiveTensorLayout>(StringComparer.Ordinal);
        foreach (var (name, initial) in source.ProtectedTensors.OrderBy(pair => pair.Key, StringComparer.Ordinal))
        {
            string target = tensorTypes[name];
            if (initial.Scheme == target)
                continue;
            if (!SourceRelativeRecipePolicy.CanReleaseFormatFreeze(source, name, target, exact) ||
                SourceRelativeRecipePolicy.ProjectEncodedBytes(source, name, target) != bytes[name])
                throw new InvalidDataException($"Export contains an unapproved competitive representation for '{name}'.");
            changes.Add(name, new(initial.Scheme, target, bytes[name]));
        }

        return changes.Count == 0 ? null : new CompetitiveSourceReplay(
            await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(path, ct), changes, keys);
    }

    public async Task<string> BuildExportArtifactFromExactTensorMapAsync(
        IReadOnlyDictionary<string, string> tensorTypes,
        string outputPath,
        string baseQuantName,
        bool forceRebuild = false,
        CancellationToken ct = default,
        bool allowMissingTensors = false,
        CompetitiveSourceReplay? competitiveReplay = null, IReadOnlyCollection<string>? originalNames = null)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (tensorTypes == null || tensorTypes.Count == 0)
            throw new ArgumentException("A clone tensor map must contain at least one tensor entry.",
                nameof(tensorTypes));

        if (string.IsNullOrWhiteSpace(outputPath))
            throw new InvalidOperationException("Export output path is required.");
        EnsureSeparateExportPath(outputPath);

        var baseQuant = BaselineQuants.ResolveBuiltInStandardBaseline(baseQuantName)
                        ?? BaselineQuants.Q8_0;

        outputPath = Path.GetFullPath(outputPath);
        string directory = Path.GetDirectoryName(outputPath)!;
        Directory.CreateDirectory(directory);
        string nativeBasePath = await EnsureBaseModelFileAsync();

        if (!forceRebuild && originalNames == null && !Config.HasSourcePreservation && Config.Current.Source.GgufPath == null &&
            File.Exists(outputPath) && new FileInfo(outputPath).Length > 0 && File.Exists(outputPath + ".success.json"))
            return outputPath;

        string staging = Path.Combine(directory, $".{Guid.NewGuid():N}.partial.gguf");
        await _cpuQuantLock.WaitAsync(ct);
        try
        {
            await RunLlamaQuantizeWithExactTensorMapAsync(
                inputFile: nativeBasePath,
                outputFile: staging,
                tensorTypes: tensorTypes,
                baseQuant: baseQuant,
                logPath: outputPath + ".quantize.log",
                ct: ct,
                allowMissingTensors: allowMissingTensors, scratchWriterHeld: false, competitiveReplay: competitiveReplay, originalNames: originalNames);

            ct.ThrowIfCancellationRequested();
            File.Move(staging, outputPath, overwrite: true);
            await BenchmarkEvidenceService.AtomicWriteAsync(outputPath + ".success.json", new { status = "success" }, ct);
            return outputPath;
        }
        finally
        {
            _cpuQuantLock.Release();
            File.Delete(staging);
        }
    }

    internal Task<ModelResourceFootprint> BuildQualifiedComponentArtifactAsync(
        IReadOnlyDictionary<string, string> tensorTypes,
        string outputPath,
        string baseQuantName,
        string componentPath,
        ComponentQualificationManifest qualification,
        CancellationToken ct = default, string? logPath = null, long? maximumArtifactBytes = null)
    {
        var payload = qualification.SelectedPayload
            ?? throw new InvalidOperationException("Component qualification has no confirmed payload.");
        foreach (var (name, tensor) in payload.Tensors)
        {
            if (!tensorTypes.TryGetValue(name, out string? requested)
                || !string.Equals(NormalizeQuantName(requested), tensor.Scheme, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Exact tensor map does not request the qualified representation of '{name}'.");
        }

        var baseQuant = BaselineQuants.ResolveBuiltInStandardBaseline(baseQuantName)
            ?? throw new ArgumentException("An exact-map component build requires a built-in carrier.", nameof(baseQuantName));
        return BuildWithQualifiedPayloadAsync(outputPath, componentPath, qualification,
            (source, staging, directory, token) => RunLlamaQuantizeWithExactTensorMapAsync(
                source, staging, tensorTypes, baseQuant, logPath: logPath ?? Path.GetFullPath(outputPath) + ".quantize.log",
                metadataWorkingDirectory: directory, ct: token),
            tensorTypes, ct, maximumArtifactBytes: maximumArtifactBytes);
    }

    internal async Task<(NormalizedComponentRecipe Recipe, ModelResourceFootprint Footprint)>
        BuildNormalizedExternalBaselineAsync(
            ExternalComponentRecipe donor, string outputPath, string carrierName,
            string componentPath, ComponentQualificationManifest qualification, CancellationToken ct = default, string? logPath = null, long? maximumArtifactBytes = null)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        _ = qualification.Write();
        var payload = qualification.SelectedPayload
            ?? throw new InvalidDataException("External baseline normalization requires a confirmed component.");

        outputPath = Path.GetFullPath(outputPath);
        EnsureSeparateExportPath(outputPath);
        string directory = Path.GetDirectoryName(outputPath)!;
        Directory.CreateDirectory(directory);
        string nativePath = await EnsureBaseModelFileAsync();
        var source = await _ggufMetadataReader.ReadAsync(nativePath, directory, ct,
            freezeFormats: Config.FreezeFormats, freezeTensorNames: Config.FreezeTensorNames, fingerprintProtectedPayloads: false);
        var recipe = ComponentRecipeNormalization.Normalize(donor, source, payload);
        var footprint = await BuildQualifiedComponentArtifactAsync(
            recipe.EffectiveTensorAssignments, outputPath, carrierName, componentPath, qualification, ct, logPath, maximumArtifactBytes);
        return (recipe, footprint);
    }

    internal Task<ModelResourceFootprint> BuildQualifiedCandidateArtifactAsync(
        HybridQuant quant,
        string outputPath,
        string componentPath,
        ComponentQualificationManifest qualification,
        CancellationToken ct = default, string? logPath = null, long? maximumArtifactBytes = null)
    {
        var (carrier, learnedOverrides) = ResolveExportCarrier(quant);
        var payload = qualification.SelectedPayload
            ?? throw new InvalidOperationException("Component qualification has no confirmed payload.");
        return BuildWithQualifiedPayloadAsync(outputPath, componentPath, qualification,
            (source, staging, directory, token) => RunLlamaQuantizeAsync(
                source, staging, carrier, learnedOverrides, logPath: logPath ?? Path.GetFullPath(outputPath) + ".quantize.log",
                metadataWorkingDirectory: directory, ct: token, qualifiedTensors: payload.Tensors),
            exactTensorTypes: null, ct, restoredGroups: quant.Tensors.Select(tensor => tensor.TGroup.Name).ToHashSet(StringComparer.Ordinal),
            maximumArtifactBytes);
    }

    internal async Task<(ScratchArtifactLease Lease, ModelResourceFootprint Footprint, NormalizedComponentRecipe? Recipe)>
        BuildQualifiedRehearsalLeaseAsync(
        HybridQuant quant,
        string componentPath,
        ComponentQualificationManifest qualification,
        long maximumArtifactBytes,
        ExternalComponentRecipe? donor,
        CancellationToken ct)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maximumArtifactBytes);
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        var kind = donor != null || quant.BaseQuant.IsExternalRepositoryBaseline
            ? ScratchArtifactKind.ExternalBaselineNormalizedSample
            : ScratchArtifactKind.QuantizedSample;
        bool overlap = Config.Current.Hardware.ExperimentalScratchOverlap &&
                       kind == ScratchArtifactKind.QuantizedSample;
        var lease = await _scratchStorage.AcquireAsync(kind, GenerateHybridName(quant), ct: ct,
            reservationBytes: overlap ? maximumArtifactBytes : 0);
        try
        {
            if (maximumArtifactBytes > new DriveInfo(lease.ScratchRoot).AvailableFreeSpace)
                throw new IOException("Insufficient scratch space for the qualified candidate.");

            NormalizedComponentRecipe? recipe = null;
            ModelResourceFootprint footprint;
            if (donor == null)
                footprint = await BuildQualifiedCandidateArtifactAsync(
                    quant, lease.GgufPath, componentPath, qualification, ct, lease.PrimaryLogPath, maximumArtifactBytes);
            else
                (recipe, footprint) = await BuildNormalizedExternalBaselineAsync(
                    donor, lease.GgufPath, quant.BaseQuant.Names[0], componentPath, qualification, ct, lease.PrimaryLogPath, maximumArtifactBytes);
            if (footprint.SerializedBytes > maximumArtifactBytes)
                throw new InvalidDataException("The qualified candidate exceeded its declared byte budget.");

            await lease.PublishForEvaluationAsync(ct);
            return (lease, footprint, recipe);
        }
        catch
        {
            await lease.DisposeAsync();
            throw;
        }
    }

    private async Task<ModelResourceFootprint> BuildWithQualifiedPayloadAsync(
        string outputPath, string componentPath, ComponentQualificationManifest qualification,
        Func<string, string, string, CancellationToken, Task<QuantizationExecutionReport>> construct,
        IReadOnlyDictionary<string, string>? exactTensorTypes, CancellationToken ct, IReadOnlySet<string>? restoredGroups = null,
        long? maximumArtifactBytes = null)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        string qualificationJson = qualification.Write();
        var resourceObjective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
        var payload = qualification.SelectedPayload!;

        outputPath = Path.GetFullPath(outputPath);
        EnsureSeparateExportPath(outputPath);
        string directory = Path.GetDirectoryName(outputPath)!;
        Directory.CreateDirectory(directory);
        string stagingPath = Path.Combine(directory, $".qualified-component-{Guid.NewGuid():N}.gguf");
        string receiptPath = stagingPath + ".qualification.json";
        string finalReceiptPath = outputPath + ".qualification.json";
        bool movedReceipt = false;
        await _cpuQuantLock.WaitAsync(ct);
        try
        {
            if (File.Exists(outputPath) || File.Exists(finalReceiptPath))
                throw new IOException("A component artifact or qualification receipt already exists at the destination.");

            string nativePath = await EnsureBaseModelFileAsync();
            string nativeHash = await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(nativePath, ct);
            if (!string.Equals(nativeHash, qualification.AuthoritativeSourceSha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Qualified component belongs to another authoritative checkpoint.");

            var names = payload.Tensors.Keys.ToArray();
            var source = await _ggufMetadataReader.ReadAsync(nativePath, directory, ct,
                freezeFormats: Config.FreezeFormats, freezeTensorNames: Config.FreezeTensorNames, fingerprintProtectedPayloads: false);
            foreach (var (name, tensor) in payload.Tensors)
            {
                if (source.ProtectedTensors.ContainsKey(name))
                    throw new InvalidDataException($"Qualified tensor '{name}' overlaps source-immutable ownership.");
                if (!source.TensorShapes.TryGetValue(name, out var shape) || shape != tensor.Shape)
                    throw new InvalidDataException($"Qualified tensor '{name}' has a different authoritative shape.");
            }

            var component = await _ggufMetadataReader.ReadAsync(componentPath, directory, ct, protectedNames: names);
            _ = resourceObjective.Measure(new FileInfo(componentPath).Length, component);
            var construction = maximumArtifactBytes is long ceiling
                ? await MonitorQualifiedOutputAsync(stagingPath, ceiling,
                    token => construct(nativePath, stagingPath, directory, token), ct)
                : await construct(nativePath, stagingPath, directory, ct);
            if (restoredGroups is { Count: > 0 })
                exactTensorTypes = construction.ResolvedOverrides.Where(item => restoredGroups.Contains(item.GroupName))
                    .ToDictionary(item => item.TensorName, item => item.SchemeName, StringComparer.Ordinal);

            var staging = await _ggufMetadataReader.ReadAsync(stagingPath, directory, ct, protectedNames: names);
            await QualifiedComponentPayloadService.InsertAsync(componentPath, component, stagingPath, staging, source,
                nativeHash, payload, ct);

            var emitted = await _ggufMetadataReader.ReadAsync(stagingPath, directory, ct, protectedNames: names);
            foreach (var (name, scheme) in exactTensorTypes ?? EmptyTensorTypes)
            {
                if (!emitted.TensorTypes.TryGetValue(name, out string? actual)
                    || !string.Equals(NormalizeQuantName(scheme), actual, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Emitted tensor '{name}' violates the exact construction map.");
            }

            var footprint = resourceObjective.Measure(new FileInfo(stagingPath).Length, emitted);
            await File.WriteAllTextAsync(receiptPath, qualificationJson, ct);
            ct.ThrowIfCancellationRequested();
            File.Move(receiptPath, finalReceiptPath);
            movedReceipt = true;
            File.Move(stagingPath, outputPath);
            return footprint;
        }
        catch
        {
            if (movedReceipt)
                await HardDeleteHelper.DeleteFileIfExistsAsync(finalReceiptPath);
            throw;
        }
        finally
        {
            try
            {
                await HardDeleteHelper.DeleteFileIfExistsAsync(stagingPath);
                await HardDeleteHelper.DeleteFileIfExistsAsync(receiptPath);
            }
            finally
            {
                _cpuQuantLock.Release();
            }
        }
    }

    internal static async Task<T> MonitorQualifiedOutputAsync<T>(
        string outputPath, long maximumBytes, Func<CancellationToken, Task<T>> construct, CancellationToken ct)
    {
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var construction = construct(cancellation.Token);
        try
        {
            while (!construction.IsCompleted)
            {
                await Task.WhenAny(construction, Task.Delay(TimeSpan.FromMilliseconds(250), ct));
                ct.ThrowIfCancellationRequested();
                CheckQualifiedOutputSize(outputPath, maximumBytes);
            }

            var result = await construction;
            CheckQualifiedOutputSize(outputPath, maximumBytes);
            return result;
        }
        catch
        {
            // Reap the writer before the caller removes its staging file and releases its lease.
            cancellation.Cancel();
            try { await construction; }
            catch { /* Keep the original reason for stopping the writer. */ }
            throw;
        }
    }

    private static void CheckQualifiedOutputSize(string outputPath, long maximumBytes)
    {
        var file = new FileInfo(outputPath);
        if (file.Exists && file.Length > maximumBytes)
            throw new IOException("The staged qualified GGUF exceeded its declared byte budget.");
    }

    private static readonly IReadOnlyDictionary<string, string> EmptyTensorTypes = new Dictionary<string, string>();

    private (HybridQuant Carrier, IReadOnlyDictionary<string, string>? LearnedOverrides) ResolveExportCarrier(HybridQuant quant)
    {
        HybridQuant quantToExecute = quant.BaseQuant.IsExternalRepositoryBaseline
            ? CreateEquivalentStandardCarrierQuantForExternalRebuild(quant)
            : quant;

        IReadOnlyDictionary<string, string>? temporaryCarrierOverrides = null;

        if (quant.BaseQuant.IsExternalRepositoryBaseline)
        {
            temporaryCarrierOverrides = TryLoadAllLearnedTensorMappings(
                canonicalBaselineKey: quant.BaseQuant.CanonicalKey,
                preferredSourceScheme: quant.BaseQuant.DefaultTensorScheme,
                allowDominantFallback: true);

            if (temporaryCarrierOverrides.Count == 0)
            {
                throw new InvalidOperationException(
                    $"Missing blanket learned mapping for external/custom baseline '{quant.BaseQuant.Names[0]}'. " +
                    "An external hybrid requires a complete learned baseline map.");
            }
        }

        return (quantToExecute, temporaryCarrierOverrides);
    }

    public async Task<string> BuildExportArtifactAsync(
        HybridQuant quant,
        string outputPath,
        bool forceRebuild = false,
        CancellationToken ct = default)
    {
        await BuildExportArtifactWithFootprintAsync(quant, outputPath, forceRebuild, ct);
        return outputPath;
    }

    internal async Task<BenchmarkResult> VerifyStandaloneFinalistAsync(MagicQuant.Models.BenchmarkSnapshotRecord snapshot,
        string path, CancellationToken ct)
    {
        var current = await BenchmarkEvidenceService.ReadCurrentAsync(snapshot.Quant, snapshot.EvidenceIdentityHash, ct)
            ?? throw new InvalidDataException("Finalist has no compatible benchmark evidence to verify.");
        var evidence = current.Result.Evidence!;
        (StandaloneTensorIdentity, StandaloneTensorIdentity)? equivalent = null;
        string? verifiedRecipe = null;
        if (evidence.SelectedGraph is { } graph)
        {
            var recipe = _tensorInventory?.ReadRecipe(graph.RecipeSha256)
                ?? throw new InvalidDataException("Selected graph finalist has no retained recipe.");
            var metadata = await _ggufMetadataReader.ReadAsync(path, current.BenchmarkDirectory, ct,
                fingerprintProtectedPayloads: false, fingerprintMetadata: true);
            string carrier = TensorRecipeExporter.LocatePrimary(_tensorInventory!, recipe);
            var primary = await _ggufMetadataReader.ReadAsync(carrier, current.BenchmarkDirectory, ct,
                fingerprintProtectedPayloads: false, fingerprintMetadata: true);
            var index = await TensorInventorySourceReader.ReadAsync(path, metadata, ct);
            if (index.Sha256 != await BenchmarkEvidenceService.HashBenchmarkArtifactAsync(path, ct))
                throw new InvalidDataException("Standalone finalist changed during verification.");

            if (metadata.MetadataSha256 != null && metadata.MetadataSha256 == primary.MetadataSha256)
            {
                TensorRecipeExporter.VerifyPayloads(recipe, index);
            }
            else
            {
                // A selected load can retain authoritative metadata while the
                // independently qualified native standalone has its own headers.
                string receiptPath = Path.Combine(current.BenchmarkDirectory, GraphBenchmarkReceipt.FileName);
                var receipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(
                    await File.ReadAllTextAsync(receiptPath, ct));
                if (receipt == null || receipt.Bind(evidence, "general") != graph)
                    throw new InvalidDataException("Standalone finalist metadata differs from the selected graph primary.");
                bool matchesNative = receipt switch
                {
                    { Production: { } production } => production.NativeMetadataSha256 == metadata.MetadataSha256,
                    { Composition: { } composition } => composition.NativeMetadataSha256 == metadata.MetadataSha256,
                    { Construction: { HasStandaloneProof: true } proof } =>
                        proof.StandaloneArtifactSha256 == index.Sha256 && proof.CarrierMetadataSha256 == primary.MetadataSha256,
                    _ => false,
                };
                if (!matchesNative)
                    throw new InvalidDataException("Standalone finalist metadata differs from the verified native plan.");
                VerifiedTensorGraphBuilder.VerifyNativeControlPayloads(recipe, index);
            }
            verifiedRecipe = recipe.Sha256;
        }
        string identityPath = Path.Combine(current.BenchmarkDirectory, StandaloneTensorIdentity.FileName);
        if (verifiedRecipe == null && File.Exists(identityPath) &&
            await BenchmarkEvidenceService.HashBenchmarkArtifactAsync(path, ct) != evidence.ModelSha256)
        {
            var original = JsonSerializer.Deserialize<StandaloneTensorIdentity>(await File.ReadAllTextAsync(identityPath, ct));
            if (original?.ArtifactSha256 != evidence.ModelSha256)
                throw new InvalidDataException("The graph tensor receipt belongs to a different measurement.");
            var metadata = await _ggufMetadataReader.ReadAsync(path, current.BenchmarkDirectory, ct,
                fingerprintProtectedPayloads: false, fingerprintMetadata: true);
            var index = await TensorInventorySourceReader.ReadAsync(path, metadata, ct);
            equivalent = (original, StandaloneTensorIdentity.Create(index, metadata));
        }

        return await _benchmarker.VerifyStandaloneFinalistAsync(snapshot.Quant, path, current.BenchmarkDirectory,
            GetBaseLogitsDirectory(), evidence, ct, equivalent, verifiedRecipe);
    }

    private async Task<QuantizationExecutionReport?> PrepareMeasuredFinalistGraphAsync(
        BenchmarkSnapshotRecord snapshot, string workingDirectory, CancellationToken ct,
        (BenchmarkResult Result, string BenchmarkDirectory)? verified = null)
    {
        if (_tensorInventory == null)
            return null;
        var current = verified ?? await BenchmarkEvidenceService.ReadCurrentAsync(snapshot.Quant, snapshot.EvidenceIdentityHash, ct);
        if (current?.Result.Evidence is not { SelectedGraph: { } graph } evidence)
            return null;

        var receipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(await File.ReadAllTextAsync(
            Path.Combine(current.Value.BenchmarkDirectory, GraphBenchmarkReceipt.FileName), ct));
        if (receipt?.Production is not { } production)
            return null;
        var migration = MtpSourceMigration.For(_tensorGraphSourceSha256);
        bool migrated = migration?.Covers(evidence, evidence.EvaluatorHash) == true;
        if (receipt.Bind(evidence, "general") != graph ||
            (!migrated && production.NativeSourceSha256 != _tensorGraphSourceSha256))
            throw new InvalidDataException("Production finalist receipt does not match its measured graph.");

        var recipe = _tensorInventory.ReadRecipe(graph.RecipeSha256)
            ?? throw new InvalidDataException("Production finalist recipe is missing.");
        string sourcePath = await EnsureBaseModelFileAsync();
        var stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(sourcePath, ct);
        var indexed = stamp == null ? null : _tensorInventory.ReadVerifiedSource(sourcePath, stamp);
        if (indexed == null || indexed.Sha256 != _tensorGraphSourceSha256)
            throw new InvalidDataException("Production finalist source no longer matches the verified tensor inventory.");
        var source = await _ggufMetadataReader.ReadAsync(sourcePath, workingDirectory, ct,
            freezeFormats: Config.FreezeFormats, freezeTensorNames: OriginalGroups.ProtectedNames(snapshot.Quant),
            fingerprintProtectedPayloads: false, readProtectedOptions: true, reuseUnchangedDirectory: true);
        if (await TensorInventorySourceReader.HashPrefixAsync(sourcePath, indexed.Tensors[0].Offset, ct) != indexed.DirectorySha256 ||
            await BenchmarkEvidenceService.ReadLinuxFileStampAsync(sourcePath, ct) != stamp)
            throw new InvalidDataException("Production finalist source changed during metadata read.");
        GgufMetadataReader.BindIndexedProtectedPayloads(source, indexed);
        var types = recipe.Entries.ToDictionary(entry => entry.TensorName, entry => entry.Type, StringComparer.Ordinal);
        var inactive = InactiveMtp.Current;
        if (inactive != null)
            foreach (var entry in inactive.Native.Values) types[entry.Name] = entry.Type;
        var strict = OriginalGroups.ProtectedNames(snapshot.Quant).ToHashSet(StringComparer.Ordinal);
        foreach (var name in source.ProtectedTensors.Keys.Where(name => types.GetValueOrDefault(name) != source.TensorTypes[name]).ToArray())
        {
            if (Config.Current.Source.StrictExternalFreezeFormats ||
                !types.TryGetValue(name, out var type) ||
                !SourceRelativeRecipePolicy.CanReleaseFormatFreeze(source, name, type, strict))
                throw new InvalidDataException($"Measured finalist changes protected tensor '{name}'.");
            source.ProtectedTensors.Remove(name);
        }

        var invocation = production.Invocation;
        var options = invocation.Arguments.ToArray();
        for (int i = 0; i + 1 < options.Length; i++)
            if (options[i] == "--imatrix")
                options[++i] = _imatrixService.GetActiveImatrixPath();
        var replay = await QualifiedGraphConstruction.DescribeAsync(invocation.Policy, options, invocation.Threads, ct);
        if (!replay.BindSource(production.NativeSourceSha256).MatchesInvocation(invocation.BindSource(production.NativeSourceSha256)))
            throw new InvalidDataException("Production finalist quantizer or calibration identity changed.");
        string bin = Path.Combine(Cache.LlamaBin!, OperatingSystem.IsWindows() ? "llama-quantize.exe" : "llama-quantize");
        var key = invocation.BindSource(production.NativeSourceSha256);
        var header = HistoricalGraphPlans.Recipe(key) == recipe.Sha256
            ? await HistoricalGraphPlans.HeaderAsync(key, Cache.ModelMagicQuantDirectory, ct) : null;
        if (header == null)
        {
            var plan = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, sourcePath, invocation.Policy,
                options, source.TensorTypes, workingDirectory, ct);
            if (plan.Metadata == null || NativeTensorPolicyPlanner.FindDifferences(recipe.Entries.ToDictionary(t => t.TensorName, t => t.Type), plan.Types).Length != 0)
                throw new InvalidDataException("Production finalist header cannot be reconstructed from its measured recipe.");
            header = plan.Metadata;
        }
        if (header.Sha256 != production.NativeMetadataSha256)
            throw new InvalidDataException("Measured native header differs from the replay header.");
        bool rebase = inactive != null && !InactiveMtp.SameTrunk(recipe, recipe, inactive.Native);
        if (migrated || rebase)
        {
            // Never export the historical MTP weights. Resolve their current
            // encodings on demand and compare every evaluated payload.
            var updated = await _tensorGraphBuilder!.TryComposeCalibratedAsync(
                source.Architecture!, types, source.ProtectedTensors.Keys.ToHashSet(StringComparer.Ordinal),
                bin, invocation.Arguments.Contains("--imatrix") ? _imatrixService.GetActiveImatrixPath() : null,
                invocation.Threads, workingDirectory, ct, _cpuQuantLock, invocation.Policy,
                indexed.Tensors.Where(t => t.Type is "NVFP4" or "MXFP4" && types[t.Name] != t.Type)
                    .Select(t => t.Name).ToHashSet(StringComparer.Ordinal));
            if (updated == null || (inactive == null
                ? !migration!.SameEvaluatedPayloads(recipe, updated.Value.Recipe)
                : updated.Value.Recipe.PrimarySourceSha256 != inactive.Source ||
                  !InactiveMtp.SameTrunk(recipe, updated.Value.Recipe, inactive.Native)))
                throw new InvalidDataException("Migrated export changed evaluated payloads or tensor assignments.");
            recipe = updated.Value.Recipe;
        }
        return new QuantizationExecutionReport
        {
            PreparedCalibratedRecipe = recipe,
            PreparedSourceMetadata = source,
            PreparedNativeMetadata = header,
            MigratedFromRecipe = migrated || rebase ? graph.RecipeSha256 : null,
            NativeInvocation = invocation,
            RequiresExactGraphReconstruction = true,
        };
    }

    internal async Task<BenchmarkResult> RebuildAndMeasureFinalistAsync(
        MagicQuant.Models.BenchmarkSnapshotRecord snapshot, CancellationToken ct)
    {
        await using var graphLease = _tensorGraphBuilder == null ? null :
            await _scratchStorage.AcquireAsync(ScratchArtifactKind.MetadataRead, GenerateHybridName(snapshot.Quant), ct: ct);
        QuantizationExecutionReport? prepared = null;
        if (graphLease != null)
            prepared = await PrepareMeasuredFinalistGraphAsync(snapshot, graphLease.LeaseDirectory, ct);
        if (graphLease != null && prepared == null)
        {
            var (carrier, overrides) = ResolveExportCarrier(snapshot.Quant);
            prepared = await RunLlamaQuantizeAsync(await EnsureBaseModelFileAsync(), graphLease.GgufPath,
                carrier, overrides, metadataWorkingDirectory: graphLease.LeaseDirectory, ct: ct,
                selectedGraphOnly: true, allowCompositionScoring: false);
        }
        await using var lease = await _scratchStorage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
            GenerateHybridName(snapshot.Quant), ct: ct);
        await BuildExportArtifactWithFootprintAsync(snapshot.Quant, lease.GgufPath, true, ct,
            lease.PrimaryLogPath, lease, prepared);
        await lease.PublishForEvaluationAsync(ct);
        return await VerifyStandaloneFinalistAsync(snapshot, lease.GgufPath, ct);
    }

    internal async Task<(ScratchArtifactLease Lease, ModelResourceFootprint Footprint)> BuildAuthoritativeRehearsalLeaseAsync(
        HybridQuant quant, long maximumArtifactBytes, CancellationToken ct)
    {
        if (Config.FreezeTensorNames.Length == 0 || quant.BaseQuant.IsExternalRepositoryBaseline)
            throw new InvalidOperationException("Authoritative rehearsal requires an exact-name policy and a built-in carrier.");

        var lease = await _scratchStorage.AcquireAsync(ScratchArtifactKind.QuantizedSample, GenerateHybridName(quant),
            ct: ct, reservationBytes: Config.Current.Hardware.ExperimentalScratchOverlap ? maximumArtifactBytes : 0);
        try
        {
            if (maximumArtifactBytes > new DriveInfo(lease.ScratchRoot).AvailableFreeSpace)
                throw new IOException("Insufficient scratch space for the source-preserved candidate.");
            var footprint = await MonitorQualifiedOutputAsync(lease.GgufPath, maximumArtifactBytes,
                token => BuildExportArtifactWithFootprintAsync(quant, lease.GgufPath, true, token, lease.PrimaryLogPath, lease), ct)
                ?? throw new InvalidDataException("The candidate has no verified source component footprint.");
            await lease.PublishForEvaluationAsync(ct);
            return (lease, footprint);
        }
        catch
        {
            await lease.DisposeAsync();
            throw;
        }
    }

    internal Task<ModelResourceFootprint?> BuildExportArtifactWithFootprintAsync(
        HybridQuant quant, string outputPath, bool forceRebuild, CancellationToken ct) =>
        BuildExportArtifactWithFootprintAsync(quant, outputPath, forceRebuild, ct, null);

    internal async Task<ModelResourceFootprint?> BuildMeasuredFinalistArtifactAsync(
        ExportedArtifactRecord artifact, string outputPath, CancellationToken ct)
    {
        var snapshot = artifact.Snapshot;
        EnsureSeparateExportPath(outputPath);
        if (snapshot.LocalMap != null) return await ExportLocalMapAsync(artifact, outputPath, ct);
        var current = await BenchmarkEvidenceService.ReadCurrentAsync(snapshot.Quant, snapshot.EvidenceIdentityHash, ct)
            ?? throw new InvalidDataException($"Missing or incompatible export measurement for {snapshot.DisplayName}.");
        var evidence = current.Result.Evidence!;
        var contract = BenchmarkEvidenceService.HashJson(new
        {
            Version = 2, snapshot.CandidateIdentity, snapshot.EvidenceIdentityHash, snapshot.SizeBytes,
            Config.FreezeFormats, Config.FreezeTensorNames, Config.Current.Source.StrictExternalFreezeFormats,
            Config.Current.Discovery.ExcludeExactSourceComponent, Config.ExactSourceComponentTensorNames,
            Path = Path.GetFullPath(outputPath)
        });
        if (MtpSourceMigration.For(_tensorGraphSourceSha256) is { } migration)
            contract = BenchmarkEvidenceService.HashJson(new { contract, migration.Current });
        if (InactiveMtp.Identity is { } inactivePolicy)
            contract = BenchmarkEvidenceService.HashJson(new { contract, inactivePolicy });
        string receipt = Path.Combine(current.BenchmarkDirectory, $"export-{contract}.json");
        string preservationPath = outputPath + ".quantize.log.preservation.json";
        if (await MeasuredExportProof.ReadAsync(receipt, outputPath, contract, ct) is { TensorTypes.Count: > 0 } proof &&
            (Config.FreezeTensorNames.Length == 0 || proof.Preservation != null))
        {
            artifact.VerifiedExport = proof;
            if (proof.Preservation != null) await File.WriteAllTextAsync(preservationPath, proof.Preservation, ct);
            var footprint = ModelResourceFootprint.Restore(proof);
            await CheckComponentAsync(footprint, proof.ArtifactSha256);
            AnsiConsole.WriteLine($"Reused verified export {Path.GetFileName(outputPath)}.");
            return footprint;
        }

        string? digest = null;
        Dictionary<string, string>? exportTypes = null;
        Dictionary<string, long>? exportBytes = null;
        var result = await BuildExportArtifactWithFootprintAsync(snapshot.Quant, outputPath, false, ct,
            measuredFinalist: snapshot, verified: current, validate: async (path, report) =>
            {
                var identity = report.StandaloneIdentity;
                digest = identity?.ArtifactSha256 ?? await BenchmarkEvidenceService.HashBenchmarkArtifactAsync(path, ct);
                if (evidence.SelectedGraph is { } graph)
                {
                    if (identity == null || (report.ExportRecipe != graph.RecipeSha256 && report.MigratedFromRecipe != graph.RecipeSha256))
                        throw new InvalidDataException("Export did not reproduce the measured graph.");
                    var graphReceipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(await File.ReadAllTextAsync(
                        Path.Combine(current.BenchmarkDirectory, GraphBenchmarkReceipt.FileName), ct));
                    if (graphReceipt?.Bind(evidence, "general") != graph ||
                        (graphReceipt.Production?.NativeMetadataSha256 ?? graphReceipt.Composition?.NativeMetadataSha256)
                            is string expected && identity.MetadataSha256 != expected)
                        throw new InvalidDataException("Export metadata does not match measured graph.");
                }
                else if (digest != evidence.ModelSha256)
                {
                    string originalPath = Path.Combine(current.BenchmarkDirectory, StandaloneTensorIdentity.FileName);
                    var original = File.Exists(originalPath) ? JsonSerializer.Deserialize<StandaloneTensorIdentity>(
                        await File.ReadAllTextAsync(originalPath, ct)) : null;
                    if (identity == null || original?.ArtifactSha256 != evidence.ModelSha256 ||
                        !original.HasSameEffectiveContent(identity))
                        throw new InvalidDataException("Export differs from the measured ordinary artifact.");
                }
                var metadata = report.OutputMetadata ?? await _ggufMetadataReader.ReadAsync(path,
                    Path.GetDirectoryName(path)!, ct, fingerprintProtectedPayloads: false);
                var types = metadata.TensorTypes;
                exportBytes = metadata.TensorPayloadBytes;
                exportTypes = types.ToDictionary(t => t.Key, t => NormalizeQuantName(t.Value), StringComparer.Ordinal);
                await CheckComponentAsync(report.SourcePreservationFootprint, digest);
            }, publishProof: async footprint =>
            {
                var preservation = Config.HasSourcePreservation && File.Exists(preservationPath)
                    ? await File.ReadAllTextAsync(preservationPath, ct) : null;
                artifact.VerifiedExport = MeasuredExportProof.Capture(outputPath, contract, digest!, footprint, exportTypes, preservation, exportBytes);
                if (artifact.VerifiedExport != null)
                    await BenchmarkEvidenceService.AtomicWriteAsync(receipt, artifact.VerifiedExport, ct);
            });
        return result;

        async Task CheckComponentAsync(ModelResourceFootprint? footprint, string hash)
        {
            if (!Config.Current.Discovery.ExcludeExactSourceComponent) return;
            if (footprint == null) throw new InvalidDataException("Component export lacks a verified footprint.");
            var measured = await SourcePreservationResourceReceipt.VerifySnapshotAsync(snapshot,
                checked((ulong)footprint.ExcludedComponentBytes), ct);
            if (measured.GraphRecipeSha256 == null && measured.ArtifactSha256 != hash)
                throw new InvalidDataException("Preserved export differs from the measured artifact.");
        }
    }

    private async Task<ModelResourceFootprint?> BuildExportArtifactWithFootprintAsync(
        HybridQuant quant, string outputPath, bool forceRebuild, CancellationToken ct, string? logPath = null, ScratchArtifactLease? scratchLease = null,
        QuantizationExecutionReport? preparedGraph = null, BenchmarkSnapshotRecord? measuredFinalist = null,
        (BenchmarkResult Result, string BenchmarkDirectory)? verified = null,
        Func<string, QuantizationExecutionReport, Task>? validate = null,
        Func<ModelResourceFootprint?, Task>? publishProof = null)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (quant == null)
            throw new ArgumentNullException(nameof(quant));

        if (string.IsNullOrWhiteSpace(outputPath))
            throw new InvalidOperationException("Export output path is required.");
        EnsureSeparateExportPath(outputPath);

        outputPath = Path.GetFullPath(outputPath);
        if (scratchLease != null && outputPath != scratchLease.GgufPath)
            throw new InvalidOperationException("The supplied scratch lease does not own the export output.");
        string directory = Path.GetDirectoryName(outputPath)!;
        Directory.CreateDirectory(directory);
        string nativeBasePath = await EnsureBaseModelFileAsync();
        if (measuredFinalist == null && !forceRebuild && !Config.HasSourcePreservation && Config.Current.Source.GgufPath == null && File.Exists(outputPath) && new FileInfo(outputPath).Length > 0 && File.Exists(outputPath + ".success.json"))
            return null;

        string staging = scratchLease == null
            ? Path.Combine(directory, $".{Guid.NewGuid():N}.partial.gguf")
            : outputPath;

        var (quantToExecute, temporaryCarrierOverrides) = ResolveExportCarrier(quant);
        await using var preparation = scratchLease == null && _tensorGraphBuilder != null
            ? await _scratchStorage.AcquireAsync(ScratchArtifactKind.MetadataRead, GenerateHybridName(quant), ct: ct)
            : null;
        var prepared = preparation == null ? preparedGraph :
            measuredFinalist != null ? await PrepareMeasuredFinalistGraphAsync(measuredFinalist, preparation.LeaseDirectory, ct, verified) : null;
        if (measuredFinalist != null && verified?.Result.Evidence?.SelectedGraph is { } selected &&
            prepared?.PreparedCalibratedRecipe?.Sha256 != selected.RecipeSha256 && prepared?.MigratedFromRecipe != selected.RecipeSha256)
            throw new InvalidDataException($"Measured graph {selected.RecipeSha256} unavailable for exact replay.");
        if (preparation != null && prepared == null)
            prepared = await RunLlamaQuantizeAsync(
            nativeBasePath, preparation.GgufPath, quantToExecute, temporaryCarrierOverrides,
            logPath: preparation.PrimaryLogPath, metadataWorkingDirectory: preparation.LeaseDirectory,
            ct: ct, selectedGraphOnly: true, allowCompositionScoring: false);
        using var claim = scratchLease == null
            ? await ScratchDeviceWriterLease.AcquireAsync(directory, ct)
            : null;

        await _cpuQuantLock.WaitAsync(ct);
        try
        {
            using var trace = PipelineTrace.Begin("finalist.export-construction");
            string buildLog = logPath ?? outputPath + ".quantize.log";
            var graphReport = await TryReconstructQualifiedFallbackAsync(prepared, staging, directory, buildLog, ct);
            if (graphReport == null && prepared?.RequiresExactGraphReconstruction == true)
                throw new InvalidDataException("Could not reconstruct the measured production finalist graph.");
            trace?.SetOutcome(new { route = graphReport != null ? "graph-standalone" : "native-standalone" });
            var report = graphReport ?? await RunLlamaQuantizeAsync(
                inputFile: nativeBasePath,
                outputFile: staging,
                quant: quantToExecute,
                temporaryCarrierOverrides: temporaryCarrierOverrides,
                logPath: logPath ?? outputPath + ".quantize.log",
                ct: ct);

            ct.ThrowIfCancellationRequested();
            if (validate != null)
            {
                string? before = LinuxEvidenceFileStamp.Read(staging);
                await validate(staging, report);
                if (before != null && before != LinuxEvidenceFileStamp.Read(staging))
                    throw new IOException("Staged artifact changed during verification.");
            }
            if (staging != outputPath)
                File.Move(staging, outputPath, overwrite: true);
            if (publishProof != null) await publishProof(report.SourcePreservationFootprint);
            await BenchmarkEvidenceService.AtomicWriteAsync(outputPath + ".success.json", new { status = "success" }, ct);
            return report.SourcePreservationFootprint;
        }
        finally
        {
            _cpuQuantLock.Release();
            if (staging != outputPath)
                File.Delete(staging);
        }
    }


    public Task<ScratchArtifactLease> BuildPureQ8ProbeLeaseAsync(CancellationToken ct = default) =>
        BuildPureProbeLeaseAsync(BaselineQuants.Q8_0, ct);

    internal async Task<string?> TryFindRetainedPureProbeAsync(BaselineQuants baseline, CancellationToken ct)
    {
        if (_tensorGraphBuilder == null || !Config.Current.Source.PreferVerifiedTensorGraph ||
            baseline.IsExternalRepositoryBaseline)
            return null;

        string sourcePath = await EnsureBaseModelFileAsync();
        var quant = HybridQuant.CreatePureBaseline(baseline);
        await using var metadata = await _scratchStorage.AcquireAsync(ScratchArtifactKind.MetadataRead,
            GenerateHybridName(quant), ct: ct);
        var report = await RunLlamaQuantizeAsync(sourcePath, metadata.GgufPath, quant,
            metadataWorkingDirectory: metadata.LeaseDirectory, logPath: metadata.PrimaryLogPath, ct: ct,
            retainedProbeOnly: true);
        return report.RetainedProbePath;
    }

    public async Task<ScratchArtifactLease> BuildPureProbeLeaseAsync(BaselineQuants baseline, CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        string basePath = await EnsureBaseModelFileAsync();

        var pureProbe = new HybridQuant
        {
            BaseQuant = baseline,
            Tensors = new List<HybridTensor>()
        };

        string modelName = GenerateHybridName(pureProbe);
        await using var preparation = Config.Current.Source.PreferVerifiedTensorGraph && _tensorGraphBuilder != null &&
            !baseline.IsExternalRepositoryBaseline
            ? await _scratchStorage.AcquireAsync(ScratchArtifactKind.MetadataRead, modelName, ct: ct)
            : null;
        QuantizationExecutionReport? prepared = null;
        if (preparation != null)
            prepared = await RunLlamaQuantizeAsync(basePath, preparation.GgufPath, pureProbe,
                logPath: preparation.PrimaryLogPath, metadataWorkingDirectory: preparation.LeaseDirectory,
                ct: ct, selectedGraphOnly: true, allowCompositionScoring: false);
        long authoritativeBytes = new FileInfo(basePath).Length;
        long capacityBudget = GetScratchCapacityBudget(authoritativeBytes);
        var lease = await _scratchStorage.AcquireAsync(ScratchArtifactKind.PureQ8Probe, modelName, ct: ct,
            reservationBytes: capacityBudget > 0 ? authoritativeBytes : 0, capacityBudgetBytes: capacityBudget);

        try
        {
            await _cpuQuantLock.WaitAsync(ct);
            try
            {
                AnsiConsole.MarkupLine($"[cyan]Building pure probe baseline:[/] {Markup.Escape(modelName)}");
                using var trace = PipelineTrace.Begin("hardware.probe-construction");
                if (await TryReconstructQualifiedFallbackAsync(prepared, lease, ct) != null)
                {
                    trace?.SetOutcome(new { route = "graph-standalone" });
                }
                else
                {
                    await RunLlamaQuantizeAsync(basePath, lease.GgufPath, pureProbe, logPath: lease.PrimaryLogPath,
                        metadataWorkingDirectory: lease.LeaseDirectory, ct: ct);
                    trace?.SetOutcome(new { route = "native-standalone" });
                }
            }
            finally
            {
                _cpuQuantLock.Release();
            }

            return lease;
        }
        catch
        {
            await lease.DisposeAsync();
            throw;
        }
    }

    // ----------------------------------------------------------------
    // Quantization
    // ----------------------------------------------------------------
    // Quantization
    // ----------------------------------------------------------------


    private async Task<QuantizationExecutionReport> RunLlamaQuantizeWithExactTensorMapAsync(
        string inputFile,
        string outputFile,
        IReadOnlyDictionary<string, string> tensorTypes,
        BaselineQuants baseQuant,
        string? logPath = null,
        string? metadataWorkingDirectory = null,
        CancellationToken ct = default,
        bool allowMissingTensors = false,
        bool scratchWriterHeld = true,
        CompetitiveSourceReplay? competitiveReplay = null, IReadOnlyCollection<string>? originalNames = null)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(inputFile) || !File.Exists(inputFile))
            throw new FileNotFoundException($"Input GGUF not found: {inputFile}");

        Directory.CreateDirectory(Path.GetDirectoryName(outputFile)!);

        string metadataDir = metadataWorkingDirectory ?? Path.GetDirectoryName(outputFile)!;
        var inputTensorMetadata = await _ggufMetadataReader.ReadAsync(inputFile, metadataDir, ct,
            freezeFormats: Config.FreezeFormats,
            freezeTensorNames: Config.FreezeTensorNames.Concat(originalNames ?? []).Distinct(StringComparer.Ordinal).ToArray());
        if (originalNames != null && (originalNames.Any(name => !tensorTypes.ContainsKey(name)) ||
            competitiveReplay?.Tensors.Keys.Intersect(originalNames, StringComparer.Ordinal).Any() == true))
            throw new InvalidDataException("Clone map omits or releases an Original tensor.");
        var requestedOverrides = tensorTypes
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(x => new RequestedTensorOverride
            {
                GroupName = "clone_exact_tensor_map",
                TensorName = x.Key,
                SchemeName = NormalizeQuantName(x.Value)
            })
            .ToList();

        var concreteOverrides = ResolveConcreteTensorOverrides(
            allTensorNames: inputTensorMetadata.TensorNames,
            requestedOverrides: requestedOverrides);

        if (competitiveReplay != null)
        {
            if (allowMissingTensors || Config.Current.Source.GgufPath == null || Config.Current.Source.StrictExternalFreezeFormats)
                throw new InvalidDataException("Competitive replay requires the configured authoritative source and a complete exact map.");
            string sourceDigest = await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(inputFile, ct);
            ValidateCompetitiveReplay(competitiveReplay, sourceDigest, inputTensorMetadata, tensorTypes,
                Config.FreezeTensorNames.ToHashSet(StringComparer.Ordinal));
            foreach (string name in competitiveReplay.Tensors.Keys)
                inputTensorMetadata.ProtectedTensors.Remove(name);
        }

        ApplyProtectedOverrides(inputTensorMetadata.ProtectedTensors, concreteOverrides, exact: true);

        var missingInManifest = inputTensorMetadata.TensorNames
            .Except(tensorTypes.Keys, StringComparer.Ordinal)
            .Take(20)
            .ToList();

        var unexpectedInManifest = tensorTypes.Keys
            .Except(inputTensorMetadata.TensorNames, StringComparer.Ordinal)
            .Take(20)
            .ToList();

        if (unexpectedInManifest.Count > 0 ||
            (!allowMissingTensors && inputTensorMetadata.TensorNames.Count != tensorTypes.Count))
        {
            throw new InvalidOperationException(
                $"Clone tensor manifest does not exactly match this model architecture. " +
                $"MissingInManifest=[{string.Join(", ", missingInManifest)}] UnexpectedInManifest=[{string.Join(", ", unexpectedInManifest)}] " +
                $"ModelTensorCount={inputTensorMetadata.TensorNames.Count} ManifestTensorCount={tensorTypes.Count}.");
        }

        var args = new List<string>(capacity: concreteOverrides.Count + 8);

        if (competitiveReplay != null)
            args.Add("--allow-requantize");
        foreach (var overrideItem in concreteOverrides)
        {
            string selector = competitiveReplay?.Tensors.ContainsKey(overrideItem.TensorName) == true
                ? $"^{Regex.Escape(overrideItem.TensorName)}$" : ResolveTypeSelector(overrideItem);
            args.AddRange(["--tensor-type", $"{selector}={overrideItem.SchemeName}"]);
        }

        string? matrix = null;
        if (_imatrixService.ShouldUseImatrixForQuant(HybridQuant.CreatePureBaseline(baseQuant)))
        {
            string imatrixPath = _imatrixService.GetActiveImatrixPath();

            string actualImatrixHash = await BenchmarkEvidenceService.HashFileAsync(imatrixPath, ct);
            if (actualImatrixHash != await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(ct))
                throw new InvalidOperationException("The quantizer imatrix differs from the active evidence identity.");

            matrix = imatrixPath;
            args.AddRange(["--imatrix", imatrixPath]);
        }

        var nativeOptions = args.ToArray();
        args.Add(inputFile);
        args.Add(outputFile);
        args.Add(baseQuant.QuantizeBaseArgumentName);
        args.Add(_quantThreadsPerProcess.ToString());

        string bin = Path.Combine(
            Cache.LlamaBin!,
            RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "llama-quantize.exe" : "llama-quantize");

        string quantizeLogPath = string.IsNullOrWhiteSpace(logPath) ? outputFile + ".quantize.log" : logPath;
        Directory.CreateDirectory(Path.GetDirectoryName(quantizeLogPath)!);
        if (competitiveReplay != null)
        {
            var plan = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, inputFile, baseQuant.QuantizeBaseArgumentName,
                nativeOptions, inputTensorMetadata.TensorTypes, metadataDirectory: _tensorGraphBuilder == null ? null : metadataDir, ct);
            if (NativeTensorPolicyPlanner.FindDifferences(tensorTypes, plan.Types).Length != 0 ||
                competitiveReplay.Tensors.Any(pair =>
                    plan.MissingCalibration.Contains(pair.Key) &&
                    NativeTensorPolicyPlanner.RequiresCalibration(pair.Value.TargetFormat, baseQuant.QuantizeBaseArgumentName)) ||
                inputTensorMetadata.TensorTypes.Any(pair => pair.Value is not ("F32" or "F16" or "BF16") &&
                    !competitiveReplay.Tensors.ContainsKey(pair.Key) && plan.Types[pair.Key] != pair.Value))
                throw new InvalidDataException("Native quantization cannot replay the approved competitive tensor map.");
        }
        QualifiedGraphConstruction? construction = null;
        if (!scratchWriterHeld && _tensorGraphBuilder != null && PathSafety.ResolveFilePath(inputFile) == _tensorGraphSourcePath &&
            inputTensorMetadata.Architecture is string architecture)
        {
            try
            {
                var invocation = await QualifiedGraphConstruction.DescribeAsync(baseQuant.QuantizeBaseArgumentName,
                    nativeOptions, _quantThreadsPerProcess, ct);
                construction = invocation.BindSource(_tensorGraphSourceSha256!);
                var (types, header, _) = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, inputFile,
                    baseQuant.QuantizeBaseArgumentName, nativeOptions, inputTensorMetadata.TensorTypes, metadataDir, ct);
                if (header != null)
                {
                    var recipe = await _tensorGraphBuilder.FindRetainedConstructionAsync(construction, types, ct);
                    recipe ??= (await _tensorGraphBuilder.TryComposeCalibratedAsync(architecture, types,
                        inputTensorMetadata.ProtectedTensors.Keys.ToHashSet(StringComparer.Ordinal),
                        bin, matrix, _quantThreadsPerProcess, metadataDir, ct,
                        nativePolicy: baseQuant.QuantizeBaseArgumentName,
                        approvedPackedReencodes: competitiveReplay?.Tensors.Keys.ToHashSet(StringComparer.Ordinal)))?.Recipe;
                    if (recipe != null)
                    {
                        var prepared = new QuantizationExecutionReport
                        {
                            PreparedCalibratedRecipe = recipe,
                            PreparedSourceMetadata = inputTensorMetadata,
                            PreparedNativeMetadata = header,
                            ConstructionIdentity = construction,
                            NativeInvocation = invocation,
                            ResolvedOverrides = concreteOverrides,
                        };
                        using var graphWriter = await ScratchDeviceWriterLease.AcquireAsync(Path.GetDirectoryName(outputFile)!, ct);
                        var reconstructed = await TryReconstructQualifiedFallbackAsync(prepared,
                            outputFile, metadataDir, quantizeLogPath, ct);
                        if (reconstructed != null)
                            return reconstructed;
                    }
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or JsonException)
            {
                PipelineTrace.Event("graph.calibrated-fallback", new { reason = ex.Message, stage = "clone" });
            }
        }
        using var nativeWriter = scratchWriterHeld ? null :
            await ScratchDeviceWriterLease.AcquireAsync(Path.GetDirectoryName(outputFile)!, ct);
        AnsiConsole.MarkupLine(
            $"[cyan]Quantizing clone artifact:[/] {Markup.Escape(Path.GetFileName(outputFile))} [grey](log: {Markup.Escape(quantizeLogPath)})[/]");

        var result = await RunLoggedProcessAsync(new MagicQuant.Runtime.NativeCommand(bin, args).CreateStartInfo(), quantizeLogPath, ct);

        if (result.ExitCode != 0)
        {
            await HardDeleteHelper.DeleteFileIfExistsAsync(outputFile);
            throw new InvalidOperationException(
                $"Clone quantization failed for '{outputFile}'. ExitCode={result.ExitCode}. See '{quantizeLogPath}'.");
        }

        if (!File.Exists(outputFile) || new FileInfo(outputFile).Length == 0)
        {
            await HardDeleteHelper.DeleteFileIfExistsAsync(outputFile);
            throw new InvalidOperationException(
                $"Clone quantization exited successfully but produced no valid GGUF output: {outputFile}");
        }

        await VerifyProtectedOutputAsync(inputTensorMetadata, outputFile, metadataDir, quantizeLogPath, ct);

        if (competitiveReplay != null)
        {
            var actual = await _ggufMetadataReader.ReadAsync(outputFile, metadataDir, ct, fingerprintProtectedPayloads: false);
            if (NativeTensorPolicyPlanner.FindDifferences(tensorTypes, actual.TensorTypes).Length != 0 ||
                competitiveReplay.Tensors.Any(pair => actual.TensorPayloadBytes.GetValueOrDefault(pair.Key, -1) != pair.Value.EncodedBytes))
                throw new InvalidDataException("The cloned artifact differs from its competitive tensor map.");
        }

        if (construction != null)
            await _tensorGraphBuilder!.RetainNativeOutputAsync(outputFile, construction, inputTensorMetadata, metadataDir, ct);

        AnsiConsole.MarkupLine($"[green]Clone quantized model ready:[/] {Markup.Escape(outputFile)}");

        return new QuantizationExecutionReport
        {
            LogPath = quantizeLogPath,
            ResolvedOverrides = concreteOverrides
        };
    }

    private async Task<QuantizationExecutionReport> RunLlamaQuantizeAsync(
        string inputFile,
        string outputFile,
        HybridQuant quant,
        IReadOnlyDictionary<string, string>? temporaryCarrierOverrides = null,
        string? logPath = null,
        string? metadataWorkingDirectory = null,
        CancellationToken ct = default,
        IReadOnlyDictionary<string, ProtectedTensor>? qualifiedTensors = null,
        bool deferQualifiedSelectedBuild = false,
        bool selectedGraphOnly = false,
        bool retainedProbeOnly = false,
        bool allowCompositionScoring = true)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(inputFile) || !File.Exists(inputFile))
            throw new FileNotFoundException($"Input GGUF not found: {inputFile}");

        if (temporaryCarrierOverrides != null || quant.BaseQuant.IsExternalRepositoryBaseline)
        {
            string nativeBase = await EnsureBaseModelFileAsync();
            if (!string.Equals(Path.GetFullPath(inputFile), Path.GetFullPath(nativeBase), StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"Quantization attempted to use non-native carrier input '{inputFile}' for external/override execution. " +
                    "External/custom baseline rebuilds must use the native base GGUF as input.");
            }
        }

        Directory.CreateDirectory(Path.GetDirectoryName(outputFile)!);

        string metadataDir = metadataWorkingDirectory ?? Path.GetDirectoryName(outputFile)!;
        string? inventoryInputPath = _tensorInventory == null
            ? null : PathSafety.ResolveFilePath(inputFile);
        inputFile = inventoryInputPath ?? inputFile;
        string? inventoryStamp = null;
        IndexedTensorSource? indexedInput = null;
        var requestFrozenNames = OriginalGroups.ProtectedNames(quant);
        if ((Config.HasSourcePreservation || requestFrozenNames.Length != 0) && _tensorInventory != null &&
            string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal))
        {
            inventoryStamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(inputFile, ct);
            if (inventoryStamp != null)
            {
                indexedInput = _tensorInventory.ReadVerifiedSource(inventoryInputPath!, inventoryStamp);
                if (indexedInput == null || indexedInput.Sha256 != _tensorGraphSourceSha256)
                    throw new InvalidDataException("Authoritative source changed after tensor inventory registration.");
            }
        }

        var inputTensorMetadata = await _ggufMetadataReader.ReadAsync(inputFile, metadataDir, ct,
            freezeFormats: Config.FreezeFormats, freezeTensorNames: requestFrozenNames,
            fingerprintProtectedPayloads: indexedInput == null && (Config.HasSourcePreservation || requestFrozenNames.Length != 0),
            readProtectedOptions: indexedInput != null,
            reuseUnchangedDirectory: _tensorInventory != null &&
                string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal));
        if (indexedInput != null)
        {
            if (await TensorInventorySourceReader.HashPrefixAsync(inputFile, indexedInput.Tensors[0].Offset, ct) != indexedInput.DirectorySha256 ||
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(inputFile, ct) != inventoryStamp)
                throw new InvalidDataException("Authoritative source directory changed after tensor inventory registration.");
            GgufMetadataReader.BindIndexedProtectedPayloads(inputTensorMetadata, indexedInput);
        }
        bool stockQualifiedCarrier = qualifiedTensors != null && !quant.BaseQuant.IsExternalRepositoryBaseline &&
            temporaryCarrierOverrides == null;
        var requestedOverrides = BuildRequestedTensorOverrides(
            quant, inputTensorMetadata.TensorNames, temporaryCarrierOverrides, stockQualifiedCarrier);
        var concreteOverrides = ResolveConcreteTensorOverrides(
            allTensorNames: inputTensorMetadata.TensorNames,
            requestedOverrides: requestedOverrides);

        bool authoritative = qualifiedTensors == null && Config.Current.Source.GgufPath != null &&
            string.Equals(PathSafety.ResolveFilePath(inputFile), PathSafety.ResolveFilePath(_paths.GetNativeBaseGgufPath()),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
        var competitiveChanges = ApplyRecipeProtection(inputTensorMetadata, quant, concreteOverrides, authoritative);
        foreach (string name in competitiveChanges.Keys)
            inputTensorMetadata.ProtectedTensors.Remove(name);
        if (qualifiedTensors != null)
        {
            ApplyQualifiedOverrides(qualifiedTensors, inputTensorMetadata, concreteOverrides);
            foreach (var group in quant.Tensors)
                if (!concreteOverrides.Any(item => item.GroupName == group.TGroup.Name && !item.IsProtected))
                    throw new InvalidOperationException($"Qualified restoration has no mutable tensors in '{group.TGroup.Name}'.");
        }
        bool shouldRequireFullLearnedCoverage = !stockQualifiedCarrier && ShouldApplyLearnedBaseCarrierBlanket(quant, temporaryCarrierOverrides);

        if (requestedOverrides.Count > 0 && concreteOverrides.Count == 0)
        {
            throw new InvalidOperationException(
                $"No concrete tensors were resolved for requested overrides when quantizing '{outputFile}'. " +
                "This means the requested tensor selectors did not match the input GGUF.");
        }

        if (shouldRequireFullLearnedCoverage)
        {
            var concreteNames = concreteOverrides
                .Select(x => x.TensorName)
                .ToHashSet(StringComparer.Ordinal);
            var missing = inputTensorMetadata.TensorNames
                .Except(concreteNames, StringComparer.Ordinal)
                .OrderBy(x => x, StringComparer.Ordinal)
                .ToList();

            if (missing.Count > 0)
            {
                throw new InvalidOperationException(
                    $"Full learned base-carrier coverage is incomplete for baseline '{quant.BaseQuant.Names[0]}'. " +
                    $"Missing={missing.Count}. Examples=[{string.Join(", ", missing.Take(15))}]. " +
                    "Use targeted YAML relearn configuration to regenerate only the affected baseline/profile truth.");
            }
        }

        var args = new List<string>(capacity: 256);
        if (competitiveChanges.Count != 0)
            args.Add("--allow-requantize");

        foreach (var overrideItem in concreteOverrides)
        {
            string selector = competitiveChanges.ContainsKey(overrideItem.TensorName)
                ? $"^{System.Text.RegularExpressions.Regex.Escape(overrideItem.TensorName)}$"
                : ResolveTypeSelector(overrideItem);
            args.AddRange(["--tensor-type", $"{selector}={overrideItem.SchemeName}"]);
        }

        string? imatrixPath = null;
        if (ShouldApplyImatrix(quant))
        {
            imatrixPath = _imatrixService.GetActiveImatrixPath();

            args.AddRange(["--imatrix", imatrixPath]);
        }

        string policy = ResolveQuantizeBaseArgument(quant, concreteOverrides);
        int nativeOptionCount = args.Count;
        args.Add(inputFile);
        args.Add(outputFile);
        args.Add(policy);
        args.Add(_quantThreadsPerProcess.ToString());

        string bin = Path.Combine(
            Cache.LlamaBin!,
            RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "llama-quantize.exe" : "llama-quantize");

        string quantizeLogPath = string.IsNullOrWhiteSpace(logPath) ? outputFile + ".quantize.log" : logPath;
        Directory.CreateDirectory(Path.GetDirectoryName(quantizeLogPath)!);

        if (competitiveChanges.Count != 0)
        {
            var replay = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, inputFile, policy,
                args.GetRange(0, nativeOptionCount), inputTensorMetadata.TensorTypes, metadataDirectory: null, ct);
            if (competitiveChanges.Any(change => replay.Types[change.Key] != change.Value.Format ||
                replay.MissingCalibration.Contains(change.Key) &&
                NativeTensorPolicyPlanner.RequiresCalibration(change.Value.Format, policy)) ||
                inputTensorMetadata.TensorTypes.Any(tensor => tensor.Value is not ("F32" or "F16" or "BF16") &&
                    !competitiveChanges.ContainsKey(tensor.Key) && replay.Types[tensor.Key] != tensor.Value))
                throw new InvalidDataException("Native quantization cannot reproduce the approved competitive tensor assignments.");
        }

        if (retainedProbeOnly)
        {
            string? retained = null;
            if (_tensorGraphBuilder != null && _tensorInventory != null &&
                string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal))
            {
                var options = args.GetRange(0, nativeOptionCount);
                var key = await _tensorGraphBuilder.IdentifyConstructionAsync(policy, options, _quantThreadsPerProcess, ct);
                if (await _tensorGraphBuilder.ReadRetainedRecipeAsync(key, ct) is { } recipe)
                {
                    var plan = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, inputFile, policy, options,
                        inputTensorMetadata.TensorTypes, metadataDir, ct);
                    if (plan.Metadata != null && recipe.Entries.Count == plan.Types.Count &&
                        recipe.Entries.All(t => plan.Types.GetValueOrDefault(t.TensorName) == t.Type))
                    {
                        var layout = await new TensorRecipeExporter(_python, _tensorInventory)
                            .MeasureLayoutAsync(recipe.Sha256, metadataDir, ct, plan.Metadata);
                        retained = await _tensorGraphBuilder.TryResolveExactCompositionStandaloneAsync(recipe, layout, metadataDir, ct);
                    }
                }
            }
            if (retained == null && Config.Current.Discovery.DiagnoseLegacyGraphControls && _tensorGraphBuilder != null &&
                Config.Current.Source.SelectedGraphQualificationPath is string probeQualificationPath &&
                string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal))
            {
                try
                {
                    var qualifications = await SelectedGraphQualification.ReadSetAsync(probeQualificationPath, ct);
                    retained = await _tensorGraphBuilder.TryResolveRetainedProbeAsync(qualifications, policy,
                        args.GetRange(0, nativeOptionCount), _quantThreadsPerProcess, ct);
                }
                catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or JsonException)
                {
                    AnsiConsole.WriteLine($"Retained hardware probe unavailable ({ex.GetType().Name}).");
                }
            }
            return new QuantizationExecutionReport { LogPath = quantizeLogPath, RetainedProbePath = retained };
        }

        NativeTensorPolicyPlanner.Plan? coveragePlan = null;
        CalibrationNormalizedRecipe? normalizedCalibration = null;
        if (imatrixPath != null && qualifiedTensors == null &&
            (policy.StartsWith("IQ", StringComparison.OrdinalIgnoreCase) ||
             policy.Equals("Q2_K_S", StringComparison.OrdinalIgnoreCase) ||
             concreteOverrides.Any(item => NativeTensorPolicyPlanner.RequiresCalibration(item.SchemeName, policy))))
        {
            try
            {
                coveragePlan = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, inputFile, policy,
                    args.GetRange(0, nativeOptionCount), inputTensorMetadata.TensorTypes,
                    selectedGraphOnly ? metadataDir : null, ct);
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException)
            {
                PipelineTrace.Event("graph.calibration-preflight-unavailable", new { reason = ex.GetType().Name });
            }

            if (coveragePlan != null)
            {
                var preserve = NativeTensorPolicyPlanner.ResolveMissingCalibrationPreservation(
                    coveragePlan, inputTensorMetadata.TensorTypes, policy);
                if (preserve.Count > 0)
                {
                    // Native selectors are first-match. Explicit preservation must precede
                    // a broad group selector that originally requested the low-bit type.
                    var retainedOverrides = preserve.Select(item => new ConcreteTensorOverride
                    {
                        TensorName = item.Key, SchemeName = item.Value, IsProtected = true,
                    }).ToList();
                    var names = preserve.Keys.ToHashSet(StringComparer.Ordinal);
                    concreteOverrides.RemoveAll(item => names.Contains(item.TensorName));
                    concreteOverrides.InsertRange(0, retainedOverrides);
                    args.RemoveRange(0, nativeOptionCount);
                    var normalizedOptions = new List<string>();
                    if (competitiveChanges.Count != 0)
                        normalizedOptions.Add("--allow-requantize");
                    foreach (var item in concreteOverrides)
                    {
                        string selector = competitiveChanges.ContainsKey(item.TensorName)
                            ? $"^{System.Text.RegularExpressions.Regex.Escape(item.TensorName)}$"
                            : ResolveTypeSelector(item);
                        normalizedOptions.AddRange(["--tensor-type", $"{selector}={item.SchemeName}"]);
                    }
                    normalizedOptions.AddRange(["--imatrix", imatrixPath]);
                    args.InsertRange(0, normalizedOptions);
                    nativeOptionCount = normalizedOptions.Count;

                    var verifiedSource = await _ggufMetadataReader.ReadAsync(inputFile, metadataDir, ct,
                        freezeFormats: Config.FreezeFormats,
                        freezeTensorNames: requestFrozenNames.Concat(names).Distinct(StringComparer.Ordinal).ToArray(),
                        fingerprintProtectedPayloads: indexedInput == null,
                        readProtectedOptions: indexedInput != null,
                        reuseUnchangedDirectory: indexedInput != null);
                    if (indexedInput != null)
                    {
                        if (await BenchmarkEvidenceService.ReadLinuxFileStampAsync(inputFile, ct) != inventoryStamp)
                            throw new InvalidDataException("Authoritative source changed during coverage normalization.");
                        GgufMetadataReader.BindIndexedProtectedPayloads(verifiedSource, indexedInput);
                    }
                    foreach (string name in competitiveChanges.Keys)
                        verifiedSource.ProtectedTensors.Remove(name);
                    inputTensorMetadata = verifiedSource;
                    coveragePlan = await NativeTensorPolicyPlanner.ResolvePlanAsync(bin, inputFile, policy,
                        args.GetRange(0, nativeOptionCount), inputTensorMetadata.TensorTypes,
                        selectedGraphOnly ? metadataDir : null, ct);
                    if (preserve.Any(item => !coveragePlan.Types.TryGetValue(item.Key, out var type) || type != item.Value) ||
                        NativeTensorPolicyPlanner.ResolveMissingCalibrationPreservation(coveragePlan, inputTensorMetadata.TensorTypes, policy).Count != 0)
                        throw new InvalidDataException("Native plan could not preserve required uncalibrated tensors exactly.");

                    normalizedCalibration = CalibrationNormalizedRecipe.Create(policy, preserve, coveragePlan.Types);
                    await BenchmarkEvidenceService.AtomicWriteAsync(quantizeLogPath + ".calibration-normalized.json", normalizedCalibration, ct);
                    PipelineTrace.Event("graph.calibration-normalized", normalizedCalibration);
                    AnsiConsole.WriteLine($"Using {normalizedCalibration.DisplayName}. Authoritative precision retained for {preserve.Count} tensors with missing required calibration.");
                }
            }
        }

        if (selectedGraphOnly && _tensorGraphBuilder != null && qualifiedTensors == null &&
            inputTensorMetadata.Architecture is string architecture &&
            string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal))
        {
            try
            {
                var nativeOptions = args.GetRange(0, nativeOptionCount);
                var invocation = await QualifiedGraphConstruction.DescribeAsync(policy, nativeOptions,
                    _quantThreadsPerProcess, ct);
                var constructionKey = invocation.BindSource(_tensorGraphSourceSha256!);
                // A recorded effective map cannot answer missing-calibration questions.
                // Only bypass ordinary planning when no coverage decision is required.
                var nativeMetadata = coveragePlan == null
                    ? await HistoricalGraphPlans.HeaderAsync(constructionKey, Cache.ModelMagicQuantDirectory, ct)
                    : null;
                var cached = nativeMetadata == null ? null :
                    await _tensorGraphBuilder.ReadRetainedRecipeAsync(constructionKey, ct);
                IReadOnlyDictionary<string, string> types;
                if (cached != null && cached.Sha256 == HistoricalGraphPlans.Recipe(constructionKey))
                    types = cached.Entries.ToDictionary(e => e.TensorName, e => e.Type);
                else
                {
                    (types, nativeMetadata, _) = coveragePlan ?? await NativeTensorPolicyPlanner.ResolvePlanAsync(bin,
                        inputFile, policy, nativeOptions, inputTensorMetadata.TensorTypes, metadataDir, ct);
                    cached = nativeMetadata == null ? null :
                        await _tensorGraphBuilder.FindRetainedConstructionAsync(constructionKey, types, ct);
                }
                if (nativeMetadata != null)
                {
                    var composed = cached == null
                        ? await _tensorGraphBuilder.TryComposeCalibratedAsync(architecture,
                            types, inputTensorMetadata.ProtectedTensors.Keys.ToHashSet(StringComparer.Ordinal),
                            bin, imatrixPath, _quantThreadsPerProcess, metadataDir, ct, _cpuQuantLock, policy,
                            competitiveChanges.Keys.ToHashSet(StringComparer.Ordinal))
                        : (cached, (IReadOnlyDictionary<string, string>)new Dictionary<string, string>());
                    if (cached != null)
                        PipelineTrace.Event("graph.reuse-native-construction", new { recipe = cached.Sha256 });
                    if (composed is { } preparedRecipe)
                    {
                        var (recipe, donors) = preparedRecipe;
                        if (quant.Tensors.Any(t => t.ExactTensorScheme == TensorWeightScheme.Original))
                        {
                            var payloads = recipe.Entries.ToDictionary(e => e.TensorName);
                            foreach (var (name, tensor) in inputTensorMetadata.ProtectedTensors)
                                if (!payloads.TryGetValue(name, out var entry) || entry.PayloadSha256 != tensor.Sha256)
                                    throw new InvalidDataException($"Selected graph changed protected payload '{name}'.");
                        }
                        if (cached == null)
                            await _tensorGraphBuilder.RememberConstructionAsync(constructionKey, recipe, ct);
                        var report = new QuantizationExecutionReport
                        {
                            LogPath = quantizeLogPath,
                            ResolvedOverrides = concreteOverrides,
                            PreparedCalibratedRecipe = recipe,
                            PreparedSourceMetadata = inputTensorMetadata,
                            PreparedNativeMetadata = nativeMetadata,
                            NativeInvocation = invocation,
                            ConstructionIdentity = constructionKey,
                            CalibrationNormalization = normalizedCalibration,
                        };
                        if (allowCompositionScoring)
                            await TryPrepareProductionGraphScoringAsync(report, recipe, donors, nativeMetadata, metadataDir, ct);
                        return report;
                    }
                }
                else
                {
                    PipelineTrace.Event("graph.calibrated-fallback", new { reason = "native-header-projection-unavailable" });
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or JsonException)
            {
                if (FindMissingImportanceTensor(ex.Message) is string missing)
                    ThrowMissingCalibration(quant, missing);
                PipelineTrace.Event("graph.calibrated-fallback", new { reason = ex.GetType().Name });
                AnsiConsole.WriteLine($"Incremental graph construction unavailable: {ex.Message}");
            }
        }

        if (Config.Current.Discovery.DiagnoseLegacyGraphControls && deferQualifiedSelectedBuild && _tensorGraphBuilder != null &&
            Config.Current.Source.SelectedGraphQualificationPath is string qualificationPath &&
            ((!quant.BaseQuant.IsExternalRepositoryBaseline && temporaryCarrierOverrides == null) ||
                (Config.Current.Source.CalibratedDenseGraph && temporaryCarrierOverrides is { Count: > 0 })) &&
            qualifiedTensors == null &&
            string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal))
        {
            try
            {
                var qualifications = await SelectedGraphQualification.ReadSetAsync(qualificationPath, ct);
                var qualified = await _tensorGraphBuilder.TryResolveQualifiedAsync(qualifications, bin, policy,
                    args.GetRange(0, nativeOptionCount), inputTensorMetadata.TensorTypes,
                    inputTensorMetadata.ProtectedTensors.Keys.ToHashSet(StringComparer.Ordinal),
                    inputTensorMetadata.ProtectedOptions, _quantThreadsPerProcess, metadataDir, ct);
                if (qualified is { } verified)
                {
                    var (recipe, proof, preferredDonors) = verified;
                    var selected = await _tensorGraphBuilder.PrepareSelectedAsync(recipe, metadataDir, ct, proof, preferredDonors);
                    var exactNames = Config.ExactSourceComponentTensorNames;
                    var footprint = exactNames.Length == 0 ? null : ModelResourceFootprint.MeasureRecipe(
                        selected.Layout, recipe,
                        ModelResourceFootprint.ResolveExactSourceComponent(inputTensorMetadata, exactNames));
                    return new QuantizationExecutionReport
                    {
                        SelectedGraph = selected,
                        SelectedRecipeTypes = recipe.Entries.Select(e => e.Type),
                        SelectedConstructionProof = proof,
                        SelectedBaselineRecipe = IsLearnableBaselineRun(quant) ? recipe : null,
                        LogPath = quantizeLogPath,
                        SourcePreservationFootprint = footprint
                    };
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or JsonException)
            {
                AnsiConsole.WriteLine($"Qualified graph construction was unavailable ({ex.GetType().Name}). Using ordinary construction.");
            }
        }

        if (selectedGraphOnly)
            return new QuantizationExecutionReport { LogPath = quantizeLogPath };

        IReadOnlyDictionary<string, string>? nativeTypePlan = null;
        if (Config.Current.Source.TensorInventoryDirectory is not null && quant.Tensors.Count == 0 &&
            !quant.BaseQuant.IsExternalRepositoryBaseline && temporaryCarrierOverrides == null && qualifiedTensors == null)
        {
            try
            {
                nativeTypePlan = await NativeTensorPolicyPlanner.ResolveAsync(bin, inputFile, policy, args.GetRange(0, nativeOptionCount),
                    inputTensorMetadata.TensorTypes, ct);
                AnsiConsole.WriteLine($"Native baseline plan resolved {nativeTypePlan.Count:N0} tensor types before construction.");
            }
            catch (Exception ex) when (ex is InvalidOperationException or InvalidDataException)
            {
                AnsiConsole.WriteLine($"Native type planning is unavailable for this baseline. Using conventional construction. {ex.Message}");
            }
        }

        QualifiedGraphConstruction? construction = null;
        NativeConstructionInvocation? nativeInvocation = null;
        if (_tensorGraphBuilder != null && _tensorGraphSourceSha256 != null &&
            string.Equals(inventoryInputPath, _tensorGraphSourcePath, StringComparison.Ordinal))
        {
            nativeInvocation = await QualifiedGraphConstruction.DescribeAsync(policy, args.GetRange(0, nativeOptionCount),
                _quantThreadsPerProcess, ct);
            construction = nativeInvocation.BindSource(_tensorGraphSourceSha256);
        }

        var psi = new MagicQuant.Runtime.NativeCommand(bin, args).CreateStartInfo();

        AnsiConsole.MarkupLine(
            $"[cyan]Quantizing:[/] {Markup.Escape(Path.GetFileName(outputFile))} [grey](log: {Markup.Escape(quantizeLogPath)})[/]");
        var result = await RunLoggedProcessAsync(psi, quantizeLogPath, ct);

        if (result.ExitCode != 0)
        {
            await HardDeleteHelper.DeleteFileIfExistsAsync(outputFile);

            if (FindMissingImportanceTensor(result.StdErr + "\n" + result.StdOut) is string missing)
                ThrowMissingCalibration(quant, missing);
            throw new InvalidOperationException(
                $"Quantization failed for '{outputFile}'. ExitCode={result.ExitCode}. See '{quantizeLogPath}'.");
        }

        if (!File.Exists(outputFile) || new FileInfo(outputFile).Length == 0)
        {
            await HardDeleteHelper.DeleteFileIfExistsAsync(outputFile);

            throw new InvalidOperationException(
                $"Quantization process exited successfully but produced no valid GGUF output: {outputFile}");
        }

        if (indexedInput != null && await BenchmarkEvidenceService.ReadLinuxFileStampAsync(inputFile, ct) != inventoryStamp)
            throw new InvalidDataException("Authoritative source changed during candidate construction.");
        var outputMetadata = inputTensorMetadata.ProtectedTensors.Count != 0 || competitiveChanges.Count != 0 || nativeTypePlan != null
            ? await _ggufMetadataReader.ReadAsync(outputFile, metadataDir, ct,
                protectedNames: inputTensorMetadata.ProtectedTensors.Keys.ToArray(),
                fingerprintProtectedPayloads: inputTensorMetadata.ProtectedTensors.Count > 0) : null;
        var sourcePreservationFootprint = await VerifyProtectedOutputAsync(inputTensorMetadata, outputFile, metadataDir, quantizeLogPath, ct, outputMetadata);
        if (competitiveChanges.Count != 0)
        {
            var actual = outputMetadata!;
            if (competitiveChanges.Any(change => actual.TensorTypes.GetValueOrDefault(change.Key) != change.Value.Format ||
                actual.TensorPayloadBytes.GetValueOrDefault(change.Key, -1) != change.Value.Bytes))
            {
                await HardDeleteHelper.DeleteFileIfExistsAsync(outputFile);
                throw new InvalidDataException("Quantizer output differs from the approved competitive tensor layout.");
            }
        }
        if (nativeTypePlan != null)
        {
            var actual = outputMetadata!;
            string[] differences = NativeTensorPolicyPlanner.FindDifferences(nativeTypePlan, actual.TensorTypes);
            await BenchmarkEvidenceService.AtomicWriteAsync(quantizeLogPath + ".native-policy.json",
                new { Policy = policy, Types = nativeTypePlan, Differences = differences, Matches = differences.Length == 0 }, ct);
            if (differences.Length > 0)
                AnsiConsole.WriteLine($"The native type plan differed for {differences.Length:N0} tensors. The conventional result remains authoritative.");
        }

        if (construction != null && construction != await _tensorGraphBuilder!.IdentifyConstructionAsync(
                policy, args.GetRange(0, nativeOptionCount), _quantThreadsPerProcess, ct))
            throw new InvalidDataException("Native quantizer or calibration changed during candidate construction.");

        if (construction != null && _tensorGraphBuilder != null)
            await _tensorGraphBuilder.RetainNativeOutputAsync(outputFile, construction, inputTensorMetadata, metadataDir, ct);

        AnsiConsole.MarkupLine($"[green]Quantized model ready:[/] {Markup.Escape(outputFile)}");

        return new QuantizationExecutionReport
        {
            LogPath = quantizeLogPath,
            ResolvedOverrides = concreteOverrides,
            OutputMetadata = outputMetadata,
            SourcePreservationFootprint = sourcePreservationFootprint,
            ConstructionIdentity = construction,
            NativeInvocation = nativeInvocation,
            CalibrationNormalization = normalizedCalibration,
        };
    }

    private void EnsureSeparateExportPath(string output)
    {
        if (string.Equals(Path.GetFullPath(output), Path.GetFullPath(_paths.GetNativeBaseGgufPath()),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new InvalidOperationException("Export output must differ from the source GGUF path.");
    }

    internal static void ApplyQualifiedOverrides(
        IReadOnlyDictionary<string, ProtectedTensor> qualifiedTensors,
        GgufTensorReadResult authoritative,
        List<ConcreteTensorOverride> overrides)
    {
        foreach (var (name, tensor) in qualifiedTensors)
        {
            if (authoritative.ProtectedTensors.ContainsKey(name) ||
                !authoritative.TensorShapes.TryGetValue(name, out var shape) || shape != tensor.Shape)
                throw new InvalidDataException($"Qualified tensor '{name}' conflicts with authoritative tensor metadata.");
        }

        overrides.RemoveAll(item => qualifiedTensors.ContainsKey(item.TensorName));
        overrides.InsertRange(0, qualifiedTensors.Select(pair => new ConcreteTensorOverride
        {
            TensorName = pair.Key,
            SchemeName = pair.Value.Scheme,
            RequiresExactName = true
        }));
    }

    internal static void ApplyProtectedOverrides(
        IReadOnlyDictionary<string, ProtectedTensor> protectedTensors,
        List<ConcreteTensorOverride> overrides,
        bool exact)
    {
        if (protectedTensors.Count == 0)
            return;

        foreach (var item in overrides.Where(x => protectedTensors.ContainsKey(x.TensorName)))
        {
            var frozen = protectedTensors[item.TensorName];
            if (exact && !string.Equals(item.SchemeName, frozen.Scheme, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Exact tensor map changes protected tensor '{item.TensorName}' from {frozen.Scheme} to {item.SchemeName}.");
        }

        overrides.RemoveAll(x => protectedTensors.ContainsKey(x.TensorName));
        overrides.InsertRange(0, protectedTensors.Select(pair => new ConcreteTensorOverride
        {
            TensorName = pair.Key,
            SchemeName = pair.Value.Scheme,
            IsProtected = true
        }));
    }

    private async Task<ModelResourceFootprint?> VerifyProtectedOutputAsync(
        GgufTensorReadResult source, string output, string workingDirectory, string logPath, CancellationToken ct,
        GgufTensorReadResult? verifiedReadback = null)
    {
        var expected = source.ProtectedTensors;
        if (expected.Count == 0)
            return null;

        try
        {
            var actual = verifiedReadback ??
                await _ggufMetadataReader.ReadAsync(output, workingDirectory, ct, protectedNames: expected.Keys.ToArray());
            EnsureProtectedOutputMatches(source, actual);

            await File.WriteAllTextAsync(logPath + ".preservation.json",
                JsonSerializer.Serialize(new { Formats = Config.FreezeFormats, ExactNames = Config.FreezeTensorNames, Tensors = expected, Options = source.ProtectedOptions }), ct);

            var exactNames = Config.ExactSourceComponentTensorNames;
            if (exactNames.Length == 0)
                return null;
            var component = ModelResourceFootprint.ResolveExactSourceComponent(source, exactNames);
            return ModelResourceFootprint.Measure(new FileInfo(output).Length, actual, component);
        }
        catch
        {
            await HardDeleteHelper.DeleteFileIfExistsAsync(output);
            throw;
        }
    }

    internal static void EnsureProtectedOutputMatches(GgufTensorReadResult source, GgufTensorReadResult output)
    {
        foreach (var (name, tensor) in source.ProtectedTensors)
        {
            if (string.IsNullOrEmpty(tensor.Sha256) ||
                !output.ProtectedTensors.TryGetValue(name, out var match) || tensor != match)
                throw new InvalidOperationException($"Quantizer failed to preserve protected tensor '{name}' ({tensor.Scheme}).");
        }

        var expectedOptions = source.ProtectedOptions;
        if (expectedOptions.ValueKind == JsonValueKind.Object &&
            expectedOptions.EnumerateObject().Any(option =>
                option.Value.ValueKind == JsonValueKind.Object &&
                option.Value.EnumerateObject().Any(entry => !source.ProtectedTensors.ContainsKey(entry.Name))))
        {
            expectedOptions = JsonSerializer.SerializeToElement(expectedOptions.EnumerateObject()
                .Select(option => new { option.Name, Entries = option.Value.EnumerateObject()
                    .Where(entry => source.ProtectedTensors.ContainsKey(entry.Name))
                    .ToDictionary(entry => entry.Name, entry => entry.Value, StringComparer.Ordinal) })
                .Where(option => option.Entries.Count > 0)
                .ToDictionary(option => option.Name, option => option.Entries, StringComparer.Ordinal));
        }
        if (!JsonElement.DeepEquals(expectedOptions, output.ProtectedOptions))
            throw new InvalidOperationException("Quantizer changed per-tensor options for protected GGUF tensors.");
    }

    private static Dictionary<string, (string Format, long Bytes)> ApplyRecipeProtection(
        GgufTensorReadResult source, HybridQuant quant, List<ConcreteTensorOverride> overrides, bool authoritative)
    {
        var changes = new Dictionary<string, (string Format, long Bytes)>(StringComparer.Ordinal);
        if (authoritative && !Config.Current.Source.StrictExternalFreezeFormats &&
            (IsCompetitiveExternalRecipe(quant.BaseQuant) ||
             quant.Tensors.Any(group => IsCompetitiveExternalRecipe(group.CandidateBaseline))))
        {
            var exactFrozen = Config.FreezeTensorNames.Concat(InactiveMtp.Names).ToHashSet(StringComparer.Ordinal);
            foreach (var item in overrides)
            {
                if (!source.ProtectedTensors.ContainsKey(item.TensorName))
                    continue;
                var groups = TReg.FindMatchingGroups(item.TensorName);
                var groupOverride = quant.Tensors.FirstOrDefault(group => groups.Contains(group.TGroup));
                var baseline = groupOverride == null ? quant.BaseQuant : groupOverride.CandidateBaseline;
                if (!IsCompetitiveExternalRecipe(baseline) ||
                    !SourceRelativeRecipePolicy.CanReleaseFormatFreeze(source, item.TensorName, item.SchemeName, exactFrozen))
                    continue;

                long bytes = SourceRelativeRecipePolicy.ProjectEncodedBytes(source, item.TensorName, item.SchemeName)!.Value;
                changes.Add(item.TensorName, (item.SchemeName, bytes));
            }
        }

        // This dictionary can be shared by two logical requests during deduplication.
        var retained = source.ProtectedTensors.Where(pair => !changes.ContainsKey(pair.Key))
            .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
        ApplyProtectedOverrides(retained, overrides, exact: false);
        return changes;
    }

    internal static void ValidateCompetitiveReplay(CompetitiveSourceReplay replay, string sourceDigest,
        GgufTensorReadResult source, IReadOnlyDictionary<string, string> tensorTypes, IReadOnlySet<string> strictNames)
    {
        if (replay.AuthoritativeSourceSha256 is not { Length: 64 } digest || !digest.All(Uri.IsHexDigit) ||
            !string.Equals(digest, sourceDigest, StringComparison.OrdinalIgnoreCase) ||
            replay.Tensors is not { Count: > 0 } || replay.RecipeKeys is not { Count: > 0 } ||
            !source.TensorTypes.Keys.ToHashSet(StringComparer.Ordinal).SetEquals(tensorTypes.Keys))
            throw new InvalidDataException("Competitive replay does not identify the authoritative source and exact tensor map.");

        foreach (var (name, layout) in replay.Tensors)
        {
            if (layout == null || source.TensorTypes.GetValueOrDefault(name) != layout.SourceFormat ||
                tensorTypes.GetValueOrDefault(name) != layout.TargetFormat ||
                !SourceRelativeRecipePolicy.CanReleaseFormatFreeze(source, name, layout.TargetFormat, strictNames) ||
                SourceRelativeRecipePolicy.ProjectEncodedBytes(source, name, layout.TargetFormat) != layout.EncodedBytes)
                throw new InvalidDataException($"Competitive replay does not authorize the requested representation of '{name}'.");
        }
    }

    internal const string CompetitiveExternalRecipeSuffix = "|competitive-native-v1";

    internal static string[] CompetitiveKeys(HybridQuant quant) =>
        quant.Tensors.Select(t => t.CandidateBaseline).Append(quant.BaseQuant)
            .Where(IsCompetitiveExternalRecipe).Select(b => b!.CanonicalKey).Distinct(StringComparer.Ordinal).ToArray();

    private static bool IsCompetitiveExternalRecipe(BaselineQuants? baseline) =>
        baseline?.IsExternalRepositoryBaseline == true &&
        baseline.CanonicalKey.EndsWith(CompetitiveExternalRecipeSuffix, StringComparison.Ordinal);

    private static string ResolveTypeSelector(ConcreteTensorOverride item) =>
        item.IsProtected || item.RequiresExactName ? $"^{System.Text.RegularExpressions.Regex.Escape(item.TensorName)}$" : item.TensorName;

    private static string ResolveQuantizeBaseArgument(
        HybridQuant quant,
        List<ConcreteTensorOverride> concreteOverrides)
    {
        if (quant.BaseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId &&
            concreteOverrides.Count > 0)
        {
            throw new InvalidOperationException(
                "Native BF16/F16/F32 + tensor overrides is disabled. " +
                "In this build of llama-quantize it produced no-op outputs for isolation tests. " +
                "Use a real carrier baseline (Q8_0 recommended) and apply only learned exact tensor overrides for the target configuration.");
        }

        return quant.BaseQuant.QuantizeBaseArgumentName;
    }

    private static HybridQuant CreateEquivalentStandardCarrierQuantForExternalRebuild(HybridQuant quant)
    {
        if (!quant.BaseQuant.IsExternalRepositoryBaseline)
            return quant;

        var standardFamily = BaselineQuants.ResolveBuiltInStandardBaseline(quant.BaseQuant.QuantizeBaseArgumentName)
                             ?? BaselineQuants.ResolveBuiltInStandardBaseline(quant.BaseQuant.Names[0])
                             ?? throw new InvalidOperationException(
                                 $"Could not resolve a built-in carrier baseline for external baseline '{quant.BaseQuant.Names[0]}' using quantize base name '{quant.BaseQuant.QuantizeBaseArgumentName}'.");

        var clone = quant.Clone();
        clone.BaseQuant = standardFamily;
        return clone;
    }

    private bool ShouldApplyImatrix(HybridQuant quant)
    {
        return _imatrixService.ShouldUseImatrixForQuant(quant);
    }

    public async Task<IReadOnlyDictionary<string, string>> ReadExactTensorTypesAsync(
        string ggufPath,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        var meta = await ReadTensorMetadataFromGgufAsync(ggufPath, Path.GetTempPath());
        return meta.TensorTypes
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .ToDictionary(x => x.Key, x => NormalizeQuantName(x.Value), StringComparer.Ordinal);
    }

    public Task ClearLearnedBaselineTensorMappingsAsync(CancellationToken ct = default)
    {
        throw new NotSupportedException(
            "Global learned tensor mapping wipes were removed. Use targeted YAML relearn options so deletion is scoped, counted, and confirmed.");
    }

    public Task InvalidateBaselineArtifactsAsync(CancellationToken ct = default)
    {
        throw new NotSupportedException(
            "Global baseline artifact invalidation was removed. Use learning.force_relearn_architecture_family, learning.force_relearn_standard_baselines, or include.force_relearn.");
    }

    public async Task<bool> HasNativeSourceLearnedTruthAsync(CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(Cache.CurrentModelId))
            return false;

        var nativeScheme = TensorWeightScheme.GetCurrentNativePrecisionScheme();

        await using var db = new MagicQuantContext();
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var baselineDefinition = await BaselineDefinitionResolver.ResolveRequiredDefinitionAsync(db, BaselineQuants.GetNativeQuant(), ct);

        return await db.LearnedBaselineTensorQuants
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinition.Id &&
                        x.TensorWeightSchemeId == nativeScheme.UniqueId)
            .AnyAsync(ct);
    }

    public async Task LearnNativeSourceTruthAsync(
        string nativeGgufPath,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(nativeGgufPath) || !File.Exists(nativeGgufPath))
            throw new FileNotFoundException($"Native GGUF path not found for learning: {nativeGgufPath}");

        var nativeScheme = TensorWeightScheme.GetCurrentNativePrecisionScheme();

        if (await HasNativeSourceLearnedTruthAsync(ct))
        {
            AnsiConsole.MarkupLine(
                $"[grey]Native-source learned truth already exists:[/] for [yellow]{Markup.Escape(nativeScheme.Names[0])}[/]. Skipping. Use targeted YAML relearn to regenerate native source truth if needed.");
            return;
        }

        var metadata = await ReadTensorMetadataFromGgufAsync(nativeGgufPath, Path.GetDirectoryName(nativeGgufPath)!);
        var ggufTruth = metadata.TensorTypes
            .ToDictionary(x => x.Key, x => NormalizeQuantName(x.Value), StringComparer.Ordinal);

        var verification = BuildTruthMapWithVerification(
            logTruth: new Dictionary<string, string>(StringComparer.Ordinal),
            ggufTruth: ggufTruth,
            baselineName: "NATIVE");
        var truth = verification.TruthByTensor;

        var audit = _tensorGroupingAuditService.Audit(truth.Keys.ToList(), truth);

        if (audit.HasFatalIssues || verification.HasFatalIssues)
        {
            var diagnosticPath = await _tensorLearningDiagnosticWriter.WriteFailureAsync(
                baselineName: $"NATIVE_{nativeScheme.Names[0]}",
                schemeName: nativeScheme.Names[0],
                sourceKind: "NativeSource",
                sourceRepository: null,
                sourceFileName: Path.GetFileName(nativeGgufPath),
                truthByTensor: truth,
                audit: audit,
                verification: verification,
                ct: ct);

            AnsiConsole.MarkupLine(
                $"[red]Tensor group learning failed.[/] See diagnostic log: [yellow]{Markup.Escape(diagnosticPath)}[/]");
            throw new InvalidOperationException(
                $"Strict tensor-group learning validation failed for baseline 'NATIVE_{nativeScheme.Names[0]}'. " +
                $"Ambiguous={audit.Ambiguous.Count}, IllegalUnresolved={audit.IllegalUnresolved.Count}, " +
                $"AllowedBaseQuantFallback={audit.BaseQuantExceptions.Count}. " +
                $"No learned tensor mappings were persisted. Diagnostic log: {diagnosticPath}");
        }

        await using var db = new MagicQuantContext();
        var scopedAiModelHashId = await ResolveCurrentScopedAiModelHashIdOrNullAsync(db, ct)
                                  ?? throw new InvalidOperationException(
                                      "Could not persist native-source learning because scoped AiModelHash row was missing.");

        var combo = await db.TensorCombos
            .AsNoTracking()
            .FirstOrDefaultAsync(x => x.BaseQuant == BaselineQuants.NativeSourceUniqueId &&
                                      x.Embeddings == 0 && x.LmHead == 0 && x.AttnQ == 0 && x.AttnKV == 0 &&
                                      x.AttnOutput == 0 && x.FfnUpGate == 0 && x.FfnDown == 0 &&
                                      x.MoeExperts == 0 && x.MoeRouter == 0, ct);

        if (combo == null)
        {
            combo = new TensorCombo((TensorConfig)HybridQuant.CreatePureBaseline(BaselineQuants.GetNativeQuant()));
            db.TensorCombos.Add(combo);
            await db.SaveChangesAsync(ct);
        }

        var benchmarkAiModelHashId = scopedAiModelHashId;
        var imatrixDefinitionId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(
            db,
            benchmarkAiModelHashId,
            createIfMissing: false,
            ct);

        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var baselineDefinition = await BaselineDefinitionResolver.ResolveRequiredDefinitionAsync(db, BaselineQuants.GetNativeQuant(), ct);

        var benchmarkId = await db.AiBenchmarks
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.AiModelHashId == benchmarkAiModelHashId &&
                        x.ImatrixDefinitionId == imatrixDefinitionId &&
                        x.TensorComboId == combo.Id)
            .OrderByDescending(x => x.Id)
            .Select(x => (Guid?)x.Id)
            .FirstOrDefaultAsync(ct);

        if (!benchmarkId.HasValue)
            throw new InvalidOperationException(
                "Native-source benchmark row is missing; benchmark base model before native-source learning.");

        var rows = truth
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(x =>
            {
                var primaryGroup = audit.GroupedByTensor[x.Key].PrimaryGroup;

                return new LearnedBaselineTensorQuant
                {
                    Id = Guid.NewGuid(),
                    AiBenchmarkId = benchmarkId.Value,
                    ArchitectureFamilyId = architectureFamilyId,
                    TensorGroupProfileId = tensorGroupProfileId,
                    BaselineQuantDefinitionId = baselineDefinition.Id,
                    TensorComboId = combo.Id,
                    AiModelHashId = scopedAiModelHashId,
                    BaselineQuantId = BaselineQuants.NativeSourceUniqueId,
                    TensorWeightSchemeId = nativeScheme.UniqueId,
                    BaselineCanonicalKey = BaselineQuants.GetNativeQuant().CanonicalKey,
                    BaselineSourceKind = BaselineQuants.GetNativeQuant().SourceKind,
                    BaselineSourceRepository = BaselineQuants.GetNativeQuant().SourceRepository,
                    BaselineSourceFileName = BaselineQuants.GetNativeQuant().SourceFileName,
                    TensorGroupId = primaryGroup?.UniqueId ?? UnknownTensorGroupId,
                    TensorName = x.Key,
                    FinalQuantType = x.Value.FinalQuantType
                };
            })
            .ToList();

        if (rows.Count == 0)
            throw new InvalidOperationException("Native-source learning produced no persistable rows.");

        await db.LearnedBaselineTensorQuants
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinition.Id &&
                        x.TensorWeightSchemeId == nativeScheme.UniqueId)
            .ExecuteDeleteAsync(ct);

        db.LearnedBaselineTensorQuants.AddRange(rows);
        await db.SaveChangesAsync(ct);

        await WriteLearningDiagnosticArtifactAsync(
            baselineName: $"NATIVE_{nativeScheme.Names[0]}",
            schemeName: nativeScheme.Names[0],
            truthByTensor: truth,
            grouped: audit.GroupedByTensor,
            allTensorNamesInModel: metadata.TensorNames,
            ambiguous: audit.Ambiguous,
            unresolved: audit.IllegalUnresolved.Select(x => x.TensorName).ToList());

        var sourcePrecision = nativeScheme.Names[0];
        var distribution = rows.GroupBy(x => x.FinalQuantType)
            .OrderByDescending(g => g.Count())
            .Select(g => $"{g.Key}:{g.Count()}")
            .ToList();

        AnsiConsole.MarkupLine(
            $"[green]Native-source learned truth:[/] precision={Markup.Escape(sourcePrecision)}, tensors={rows.Count}, unresolved={audit.IllegalUnresolved.Count}, ambiguous={audit.Ambiguous.Count}, baseFallback={audit.BaseQuantExceptions.Count}, dist={Markup.Escape($"[{string.Join(", ", distribution)}]")}");
    }

    private static bool IsLearnableBaselineRun(HybridQuant quant)
    {
        return quant.Tensors.Count == 0 &&
               quant.BaseQuant.UniqueId != BaselineQuants.NativeSourceUniqueId &&
               quant.BaseQuant.DefaultTensorScheme != null;
    }

    private async Task LearnAndPersistBaselineTensorMapAsync(
        HybridQuant quant,
        string quantizedModelPath,
        QuantizationExecutionReport? report,
        CancellationToken ct)
    {
        if (!IsLearnableBaselineRun(quant))
            return;

        if (quant.BaseQuant.IsExternalRepositoryBaseline)
        {
            string nativeBasePath = await EnsureBaseModelFileAsync();
            await ValidateExternalBaselineTensorParityOrThrow(nativeBasePath, quantizedModelPath);
        }

        string logPath = report?.LogPath ?? (quantizedModelPath + ".quantize.log");
        var parsed = ParseQuantizeLogForTensorTypes(logPath);
        var ggufMetadata = await ReadTensorMetadataFromGgufAsync(quantizedModelPath, Path.GetDirectoryName(quantizedModelPath)!);
        var ggufTruth = ggufMetadata.TensorTypes
            .ToDictionary(x => x.Key, x => NormalizeQuantName(x.Value), StringComparer.Ordinal);

        if (parsed.Count == 0 && ggufTruth.Count == 0)
        {
            throw new InvalidOperationException(
                $"Strict tensor learning failed for baseline '{quant.BaseQuant.Names[0]}': no tensor truth could be read from either the quantize log or GGUF metadata. " +
                $"QuantizedModelPath={quantizedModelPath}; LogPath={logPath}");
        }

        await PersistVerifiedBaselineTruthAsync(quant, parsed, ggufTruth, ggufMetadata.TensorNames, ct);
    }

    private async Task PersistVerifiedBaselineTruthAsync(HybridQuant quant, Dictionary<string, string> parsed,
        Dictionary<string, string> ggufTruth, IReadOnlyList<string> tensorNames, CancellationToken ct)
    {
        var tensorScheme = quant.BaseQuant.DefaultTensorScheme!;
        var verification = BuildTruthMapWithVerification(parsed, ggufTruth, quant.BaseQuant.Names[0]);
        var truth = verification.TruthByTensor;
        if (truth.Count == 0)
            throw new InvalidOperationException(
                $"No verified tensor truth entries were available for baseline '{quant.BaseQuant.Names[0]}'.");

        var audit = _tensorGroupingAuditService.Audit(truth.Keys.ToList(), truth);
        if (audit.HasFatalIssues || verification.HasFatalIssues)
        {
            var diagnosticPath = await _tensorLearningDiagnosticWriter.WriteFailureAsync(
                baselineName: quant.BaseQuant.Names[0],
                schemeName: tensorScheme.Names[0],
                sourceKind: quant.BaseQuant.SourceKind.ToString(),
                sourceRepository: quant.BaseQuant.SourceRepository,
                sourceFileName: quant.BaseQuant.SourceFileName,
                truthByTensor: truth,
                audit: audit,
                verification: verification,
                ct: ct);

            AnsiConsole.MarkupLine(
                $"[red]Tensor group learning failed.[/] See diagnostic log: [yellow]{Markup.Escape(diagnosticPath)}[/]");
            throw new InvalidOperationException(
                $"Strict tensor-group learning validation failed for baseline '{quant.BaseQuant.Names[0]}'. " +
                $"Ambiguous={audit.Ambiguous.Count}, " +
                $"IllegalUnresolved={audit.IllegalUnresolved.Count}, " +
                $"AllowedBaseQuantFallback={audit.BaseQuantExceptions.Count}. " +
                $"No learned tensor mappings were persisted. " +
                $"Diagnostic log: {diagnosticPath}");
        }

        await using var db = new MagicQuantContext();

        var scopedAiModelHashId = await ResolveCurrentScopedAiModelHashIdOrNullAsync(db, ct);
        if (scopedAiModelHashId == null)
            throw new InvalidOperationException(
                "Unable to persist learned mappings because scoped AiModelHash row was not found.");

        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var baselineDefinition = await BaselineDefinitionResolver.ResolveRequiredDefinitionAsync(db, quant.BaseQuant, ct);

        var combo = await db.TensorCombos
            .AsNoTracking()
            .FirstAsync(x => x.BaseQuant == quant.BaseQuant.UniqueId &&
                             x.Embeddings == 0 && x.LmHead == 0 && x.AttnQ == 0 && x.AttnKV == 0 &&
                             x.AttnOutput == 0 && x.FfnUpGate == 0 && x.FfnDown == 0 && x.MoeExperts == 0 &&
                             x.MoeRouter == 0, ct);

        var benchmarkAiModelHashId = scopedAiModelHashId.Value;
        var imatrixDefinitionId =
            await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, benchmarkAiModelHashId,
                createIfMissing: false, ct);

        var benchmarkId = await db.AiBenchmarks
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.AiModelHashId == benchmarkAiModelHashId &&
                        x.ImatrixDefinitionId == imatrixDefinitionId &&
                        x.TensorComboId == combo.Id)
            .OrderByDescending(x => x.Id)
            .Select(x => (Guid?)x.Id)
            .FirstOrDefaultAsync(ct);

        if (!benchmarkId.HasValue)
            throw new InvalidOperationException(
                $"Unable to persist learned mappings because no AiBenchmark exists for baseline '{quant.BaseQuant.Names[0]}'.");

        var rows = truth
            .OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(kv =>
            {
                var match = audit.GroupedByTensor[kv.Key];

                return new LearnedBaselineTensorQuant
                {
                    Id = Guid.NewGuid(),
                    AiBenchmarkId = benchmarkId.Value,
                    ArchitectureFamilyId = architectureFamilyId,
                    TensorGroupProfileId = tensorGroupProfileId,
                    BaselineQuantDefinitionId = baselineDefinition.Id,
                    TensorComboId = combo.Id,
                    AiModelHashId = scopedAiModelHashId.Value,
                    BaselineQuantId = quant.BaseQuant.UniqueId,
                    TensorWeightSchemeId = tensorScheme.UniqueId,
                    TensorGroupId = match.PrimaryGroup?.UniqueId ?? UnknownTensorGroupId,
                    BaselineCanonicalKey = quant.BaseQuant.CanonicalKey,
                    BaselineSourceKind = quant.BaseQuant.SourceKind,
                    BaselineSourceRepository = quant.BaseQuant.SourceRepository,
                    BaselineSourceFileName = quant.BaseQuant.SourceFileName,
                    TensorName = kv.Key,
                    FinalQuantType = kv.Value.FinalQuantType
                };
            })
            .ToList();

        if (rows.Count == 0)
            throw new InvalidOperationException(
                $"Learning baseline '{quant.BaseQuant.Names[0]}' produced no persistable rows.");

        await using var transaction = await db.Database.BeginTransactionAsync(ct);
        await db.LearnedBaselineTensorQuants
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinition.Id &&
                        x.TensorWeightSchemeId == tensorScheme.UniqueId)
            .ExecuteDeleteAsync(ct);

        db.LearnedBaselineTensorQuants.AddRange(rows);
        await db.SaveChangesAsync(ct);
        await transaction.CommitAsync(ct);

        await WriteLearningDiagnosticArtifactAsync(
            baselineName: quant.BaseQuant.Names[0],
            schemeName: tensorScheme.Names[0],
            truthByTensor: truth,
            grouped: audit.GroupedByTensor,
            allTensorNamesInModel: tensorNames.ToList(),
            ambiguous: audit.Ambiguous,
            unresolved: audit.IllegalUnresolved.Select(x => x.TensorName).ToList());

        AnsiConsole.MarkupLine(
            $"[green]Learned baseline tensor mapping persisted:[/] [cyan]{rows.Count:N0}[/] row(s) for [yellow]{Markup.Escape(quant.BaseQuant.Names[0])}[/].");
    }

    private Dictionary<string, string> ParseQuantizeLogForTensorTypes(string logPath)
    {
        if (!File.Exists(logPath))
        {
            AnsiConsole.MarkupLine(
                $"[red]WARNING:[/] quantization log does not exist, cannot learn tensor mapping: {Markup.Escape(logPath)}");
            return new Dictionary<string, string>(StringComparer.Ordinal);
        }

        var byTensor = new Dictionary<string, string>(StringComparer.Ordinal);

        foreach (var raw in File.ReadLines(logPath))
        {
            var match = TensorLogLineRegex.Match(raw);
            if (!match.Success)
                continue;

            string tensorName = match.Groups["tensor"].Value.Trim();
            string declaredType = NormalizeQuantName(match.Groups["type"].Value);

            string final = declaredType;
            var convert = match.Groups["convert"];
            if (convert.Success && !string.IsNullOrWhiteSpace(convert.Value))
                final = NormalizeQuantName(convert.Value);

            byTensor[tensorName] = final;
        }

        return byTensor;
    }

    private TensorTruthVerificationResult BuildTruthMapWithVerification(
        IReadOnlyDictionary<string, string> logTruth,
        IReadOnlyDictionary<string, string> ggufTruth,
        string baselineName)
    {
        var allNames = logTruth.Keys
            .Concat(ggufTruth.Keys)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(x => x, StringComparer.Ordinal)
            .ToList();

        var result = new Dictionary<string, LearnedTensorTruth>(StringComparer.Ordinal);
        var hardMismatches = new List<TensorTruthMismatch>();
        var softMismatches = new List<TensorTruthMismatch>();
        var logOnly = new List<string>();

        foreach (var name in allNames)
        {
            var inLog = logTruth.TryGetValue(name, out var logType);
            var inGguf = ggufTruth.TryGetValue(name, out var ggufType);

            if (inLog && inGguf)
            {
                if (string.Equals(logType, ggufType, StringComparison.OrdinalIgnoreCase))
                {
                    result[name] = new LearnedTensorTruth(name, ggufType!, LearningSource.Both);
                }
                else
                {
                    // GGUF is the final artifact truth. The log is secondary evidence only.
                    // A log/GGUF disagreement is useful diagnostic information, but it is
                    // not fatal as long as GGUF truth exists.
                    result[name] = new LearnedTensorTruth(name, ggufType!, LearningSource.BothWithMismatch);

                    softMismatches.Add(new TensorTruthMismatch
                    {
                        TensorName = name,
                        LogQuantType = logType!,
                        GgufQuantType = ggufType!,
                        IsHighSeverity = IsHighSeverityMismatch(logType!, ggufType!)
                    });
                }
            }
            else if (inGguf)
            {
                result[name] = new LearnedTensorTruth(name, ggufType!, LearningSource.GgufOnly);
            }
            else if (inLog)
            {
                // Log-only entries are not reliable enough to learn from because there is no
                // final GGUF artifact truth confirming them.
                logOnly.Add($"{name}:{logType}");
            }
        }

        if (softMismatches.Count > 0)
        {
            var highSeverityCount = softMismatches.Count(x => x.IsHighSeverity);
            var lowSeverityCount = softMismatches.Count - highSeverityCount;

            var severitySummary = highSeverityCount > 0 && lowSeverityCount > 0
                ? $"{highSeverityCount} high-severity, {lowSeverityCount} low-severity"
                : highSeverityCount > 0
                    ? $"{highSeverityCount} high-severity"
                    : $"{lowSeverityCount} low-severity";

            AnsiConsole.MarkupLine(
                $"[yellow]GGUF/log mismatch:[/] Baseline [yellow]{Markup.Escape(baselineName)}[/] had {softMismatches.Count} tensor type disagreement(s) ({severitySummary}). GGUF artifact truth was used.");

            AnsiConsole.MarkupLine(
                $"[grey]Examples: {Markup.Escape(string.Join(" | ", softMismatches.Take(6).Select(x => $"{x.TensorName}: log={x.LogQuantType} gguf={x.GgufQuantType}")))}[/]");
        }

        if (logOnly.Count > 0)
        {
            AnsiConsole.MarkupLine(
                $"[yellow]GGUF/log mismatch:[/] Baseline [yellow]{Markup.Escape(baselineName)}[/] produced {logOnly.Count} log-only tensor mapping(s) with no GGUF artifact truth. They were ignored.");

            AnsiConsole.MarkupLine(
                $"[grey]Examples: {Markup.Escape(string.Join(" | ", logOnly.Take(6)))}[/]");
        }

        return new TensorTruthVerificationResult
        {
            TruthByTensor = result,

            // Deliberately empty for log-vs-GGUF disagreements where GGUF truth exists.
            // GGUF wins, so these are diagnostics, not fatal validation failures.
            HardMismatches = hardMismatches,

            SoftMismatches = softMismatches,
            LogOnly = logOnly
        };
    }

    private static bool IsHighSeverityMismatch(string logType, string ggufType)
    {
        bool logHighPrecision = IsHighPrecisionType(logType);
        bool ggufHighPrecision = IsHighPrecisionType(ggufType);
        return logHighPrecision != ggufHighPrecision;
    }

    private async Task WriteLearningDiagnosticArtifactAsync(
        string baselineName,
        string schemeName,
        IReadOnlyDictionary<string, LearnedTensorTruth> truthByTensor,
        IReadOnlyDictionary<string, TensorGroupingResult> grouped,
        IReadOnlyCollection<string> allTensorNamesInModel,
        IReadOnlyCollection<TensorGroupingAuditIssue> ambiguous,
        IReadOnlyCollection<string> unresolved)
    {
        var summaries = new List<object>();
        var severeCoverageIssues = new List<string>();

        foreach (var group in TReg.All.OrderBy(x => x.UniqueId))
        {
            var expected = allTensorNamesInModel
                .Where(x => group.Tensors.Any(p => Regex.IsMatch(x, $"^{p}$")))
                .OrderBy(x => x, StringComparer.Ordinal)
                .ToList();

            var learned = truthByTensor
                .Where(x => grouped.TryGetValue(x.Key, out var g) && g.PrimaryGroup?.UniqueId == group.UniqueId)
                .Select(x => x.Key)
                .OrderBy(x => x, StringComparer.Ordinal)
                .ToList();

            var unmatched = expected.Except(learned, StringComparer.Ordinal).Take(20).ToList();
            var unexpected = learned.Except(expected, StringComparer.Ordinal).Take(20).ToList();

            var distribution = truthByTensor
                .Where(x => learned.Contains(x.Key, StringComparer.Ordinal))
                .GroupBy(x => x.Value.FinalQuantType)
                .OrderByDescending(g => g.Count())
                .ToDictionary(g => g.Key, g => g.Count());

            var sourceCounts = truthByTensor
                .Where(x => learned.Contains(x.Key, StringComparer.Ordinal))
                .GroupBy(x => x.Value.Source.ToString())
                .ToDictionary(g => g.Key, g => g.Count());

            summaries.Add(new
            {
                Group = group.Name,
                ExpectedTensorCount = expected.Count,
                LearnedTensorCount = learned.Count,
                UnmatchedExpected = unmatched,
                UnexpectedLearned = unexpected,
                Ambiguous = ambiguous.Where(x => x.MatchedGroups.Contains(group.Name)).Select(x => x.TensorName)
                    .Take(20).ToList(),
                QuantDistribution = distribution,
                SourceDistribution = sourceCounts
            });

            var distShort = distribution.Count == 0
                ? "none"
                : string.Join(", ", distribution.Select(kv => $"{kv.Key}:{kv.Value}"));

            var srcShort = sourceCounts.Count == 0
                ? "none"
                : string.Join(", ", sourceCounts.Select(kv => $"{kv.Key}:{kv.Value}"));

            var label = $"[learn:{baselineName}:{group.Name}]";

            AnsiConsole.MarkupLine(
                $"[grey]{Markup.Escape(label)} " +
                $"expected={expected.Count} " +
                $"learned={learned.Count} " +
                $"unmatched={unmatched.Count} " +
                $"ambiguous={ambiguous.Count(x => x.MatchedGroups.Contains(group.Name))} " +
                $"dist={Markup.Escape($"[{distShort}]")} " +
                $"src={Markup.Escape($"[{srcShort}]")}[/]");

            if (expected.Count > 0 && unmatched.Count > 0)
            {
                severeCoverageIssues.Add(
                    $"{group.Name}: expected={expected.Count} learned={learned.Count} unmatched={unmatched.Count}");
            }
        }

        var artifact = new
        {
            Baseline = baselineName,
            Scheme = schemeName,
            TotalTruthTensors = truthByTensor.Count,
            UnresolvedTensorCount = unresolved.Count,
            AmbiguousTensorCount = ambiguous.Count,
            GeneratedUtc = DateTime.UtcNow,
            Groups = summaries
        };

        string debugDir = Path.Combine(_paths.BenchDir, "_learning_debug");
        Directory.CreateDirectory(debugDir);
        string path = Path.Combine(debugDir, $"{baselineName}_{schemeName}_learned_map.json");
        await File.WriteAllTextAsync(path,
            JsonSerializer.Serialize(artifact, new JsonSerializerOptions { WriteIndented = true }));

        AnsiConsole.MarkupLine(
            $"[grey]Learned mapping diagnostic written:[/] {Markup.Escape(path)}");

        if (severeCoverageIssues.Count > 0)
        {
            AnsiConsole.MarkupLine(
                $"[yellow]WARNING:[/] Baseline learning coverage was incomplete for {severeCoverageIssues.Count} group(s): " +
                $"{Markup.Escape(string.Join(" | ", severeCoverageIssues.Take(8)))}");
        }
    }

    private static TensorWeightScheme? TryResolveBaseTensorScheme(BaselineQuants baseQuant)
    {
        if (baseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId)
            return TensorWeightScheme.GetCurrentNativePrecisionScheme();

        return baseQuant.DefaultTensorScheme;
    }

    private static HashSet<string> GetExpectedTensorNamesForGroup(
        TensorGroup group,
        IReadOnlyCollection<string> sourceTensorNames)
    {
        return sourceTensorNames
            .Where(x => group.Tensors.Any(p => Regex.IsMatch(x, $"^{p}$")))
            .ToHashSet(StringComparer.Ordinal);
    }


    private List<RequestedTensorOverride> BuildRequestedTensorOverrides(
        HybridQuant quant,
        IReadOnlyCollection<string> sourceTensorNames,
        IReadOnlyDictionary<string, string>? temporaryCarrierOverrides = null,
        bool stockQualifiedCarrier = false)
    {
        var result = new List<RequestedTensorOverride>();
        bool hasExplicitGroupOverrides = quant.Tensors != null && quant.Tensors.Count > 0;
        bool shouldApplyBaseCarrierBlanket = !stockQualifiedCarrier &&
            ShouldApplyLearnedBaseCarrierBlanket(quant, temporaryCarrierOverrides);
        var baseScheme = TryResolveBaseTensorScheme(quant.BaseQuant);
        if (shouldApplyBaseCarrierBlanket)
        {
            var blanket = LoadBaseCarrierTensorMappingsOrThrow(
                quant, temporaryCarrierOverrides, requireFullCoverage: true);
            foreach (var kv in blanket.OrderBy(x => x.Key, StringComparer.Ordinal))
            {
                result.Add(new RequestedTensorOverride
                {
                    GroupName = "base_carrier",
                    TensorName = kv.Key,
                    SchemeName = kv.Value
                });
            }
        }

        if (quant.Tensors == null || !hasExplicitGroupOverrides)
            return result;

        foreach (var hybrid in quant.Tensors)
        {
            if (hybrid?.TGroup == null)
                continue;

            hybrid.ValidateOrThrow();

            if (hybrid.MaterializedTensorScheme.UniqueId == TensorWeightScheme.NULL.UniqueId)
                continue;

            var expectedForGroup = GetExpectedTensorNamesForGroup(hybrid.TGroup, sourceTensorNames);
            if (expectedForGroup.Count == 0)
                continue;

            switch (hybrid.OverrideMode)
            {
                case HybridTensorOverrideMode.ExactTensorScheme:
                    {
                        var exactScheme = hybrid.ExactTensorScheme!;
                        // ORG is already resolved by the per-request source protection mask.
                        if (exactScheme == TensorWeightScheme.Original) continue;
                        if (!quant.BaseQuant.IsExternalRepositoryBaseline && baseScheme != null &&
                            exactScheme.UniqueId == baseScheme.UniqueId)
                            continue;

                        string schemeName = ResolveSchemeName(exactScheme);
                        foreach (var tensorName in expectedForGroup.OrderBy(x => x, StringComparer.Ordinal))
                        {
                            result.Add(new RequestedTensorOverride
                            {
                                GroupName = hybrid.TGroup.Name,
                                TensorName = tensorName,
                                SchemeName = schemeName
                            });
                        }

                        break;
                    }

                case HybridTensorOverrideMode.LearnedBaselineCandidate:
                    {
                        var sourceBaseline = hybrid.CandidateBaseline!;
                        var learned = TryLoadLearnedTensorMapping(
                            sourceBaseline: sourceBaseline,
                            targetGroup: hybrid.TGroup,
                            preferredSourceScheme: sourceBaseline.DefaultTensorScheme,
                            allowDominantFallback: false);

                        if (learned.Count == 0)
                            throw new InvalidOperationException(
                                $"Missing required learned baseline mapping for group '{hybrid.TGroup.Name}' + baseline '{sourceBaseline.Names[0]}'. Use targeted YAML relearn configuration to regenerate only the affected baseline/profile truth.");

                        var learnedNames = learned.Keys.ToHashSet(StringComparer.Ordinal);
                        var missingExpected = expectedForGroup.Except(learnedNames).OrderBy(x => x).ToList();
                        var unexpectedLearned = learnedNames.Except(expectedForGroup).OrderBy(x => x).ToList();

                        if (missingExpected.Count > 0 || unexpectedLearned.Count > 0)
                        {
                            var missingText = missingExpected.Count == 0
                                ? "none"
                                : string.Join(", ", missingExpected.Take(15));
                            var unexpectedText = unexpectedLearned.Count == 0
                                ? "none"
                                : string.Join(", ", unexpectedLearned.Take(15));
                            throw new InvalidOperationException(
                                $"Learned mapping coverage mismatch for group '{hybrid.TGroup.Name}' + baseline '{sourceBaseline.Names[0]}'. Expected={expectedForGroup.Count}, Learned={learnedNames.Count}, Missing=[{missingText}], Unexpected=[{unexpectedText}].");
                        }

                        foreach (var kv in learned.OrderBy(x => x.Key, StringComparer.Ordinal))
                        {
                            result.Add(new RequestedTensorOverride
                            {
                                GroupName = hybrid.TGroup.Name,
                                TensorName = kv.Key,
                                SchemeName = kv.Value
                            });
                        }

                        break;
                    }

                default:
                    throw new InvalidOperationException(
                        $"Hybrid tensor for group '{hybrid.TGroup.Name}' has unsupported override mode '{hybrid.OverrideMode}'.");
            }
        }

        return result;
    }

    private bool ShouldApplyLearnedBaseCarrierBlanket(
        HybridQuant quant,
        IReadOnlyDictionary<string, string>? temporaryCarrierOverrides = null)
    {
        bool hasTemporaryCarrierOverrides = temporaryCarrierOverrides != null && temporaryCarrierOverrides.Count > 0;
        bool hasExplicitGroupOverrides = quant.Tensors != null && quant.Tensors.Count > 0;

        return hasTemporaryCarrierOverrides ||
               quant.BaseQuant.IsExternalRepositoryBaseline ||
               hasExplicitGroupOverrides;
    }

    private Dictionary<string, string> LoadBaseCarrierTensorMappingsOrThrow(
        HybridQuant quant,
        IReadOnlyDictionary<string, string>? temporaryCarrierOverrides,
        bool requireFullCoverage)
    {
        var blanket = temporaryCarrierOverrides != null && temporaryCarrierOverrides.Count > 0
            ? new Dictionary<string, string>(temporaryCarrierOverrides, StringComparer.Ordinal)
            : TryLoadAllLearnedTensorMappings(
                canonicalBaselineKey: quant.BaseQuant.CanonicalKey,
                preferredSourceScheme: quant.BaseQuant.DefaultTensorScheme,
                allowDominantFallback: false);

        if (requireFullCoverage && blanket.Count == 0)
        {
            throw new InvalidOperationException(
                $"Missing full learned base-carrier mapping for baseline '{quant.BaseQuant.Names[0]}'. " +
                "Use targeted YAML relearn configuration before applying learned tensor configurations.");
        }

        return blanket;
    }

    private Dictionary<string, string> TryLoadAllLearnedTensorMappings(
        string canonicalBaselineKey,
        TensorWeightScheme? preferredSourceScheme = null,
        bool allowDominantFallback = false)
    {
        using var db = new MagicQuantContext();
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var normalizedCanonicalKey = BaselineDefinitionResolver.NormalizeCanonicalKey(canonicalBaselineKey);
        var baselineDefinitionId = db.BaselineQuantDefinitions
            .AsNoTracking()
            .Where(x => (x.ArchitectureFamilyId == architectureFamilyId || x.ArchitectureFamilyId == null) &&
                        x.NormalizedCanonicalKey == normalizedCanonicalKey)
            .OrderByDescending(x => x.ArchitectureFamilyId.HasValue)
            .Select(x => (int?)x.Id)
            .FirstOrDefault();

        if (!baselineDefinitionId.HasValue)
            return new Dictionary<string, string>(StringComparer.Ordinal);

        var allRows = db.LearnedBaselineTensorQuants
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinitionId.Value)
            .OrderBy(x => x.TensorName)
            .ToList();

        if (allRows.Count == 0)
            return new Dictionary<string, string>(StringComparer.Ordinal);

        var rows = allRows;
        if (preferredSourceScheme != null)
        {
            var preferred = allRows.Where(x => x.TensorWeightSchemeId == preferredSourceScheme.UniqueId).ToList();
            if (preferred.Count > 0)
                rows = preferred;
            else if (!allowDominantFallback)
                return new Dictionary<string, string>(StringComparer.Ordinal);
        }

        if (rows.Select(x => x.TensorWeightSchemeId).Distinct().Count() > 1)
        {
            if (!allowDominantFallback)
                return new Dictionary<string, string>(StringComparer.Ordinal);

            var dominantSchemeId = rows.GroupBy(x => x.TensorWeightSchemeId)
                .OrderByDescending(g => g.Count())
                .ThenBy(g => g.Key)
                .Select(g => g.Key)
                .First();
            rows = rows.Where(x => x.TensorWeightSchemeId == dominantSchemeId).ToList();
        }

        var result = new Dictionary<string, string>(StringComparer.Ordinal);

        foreach (var row in rows)
        {
            var appliedSchemeName =
                NativePrecisionNormalization.NormalizeLearnedFinalQuantTypeForApplication(row.FinalQuantType);

            if (string.IsNullOrWhiteSpace(appliedSchemeName))
            {
                throw new InvalidOperationException(
                    $"Learned tensor mapping for tensor '{row.TensorName}' on baseline key '{canonicalBaselineKey}' " +
                    $"returned an empty normalized scheme name. Observed FinalQuantType='{row.FinalQuantType}'.");
            }

            result[row.TensorName] = appliedSchemeName;
        }

        return result;
    }

    private Dictionary<string, string> TryLoadLearnedTensorMapping(
        BaselineQuants sourceBaseline,
        TensorGroup targetGroup,
        TensorWeightScheme? preferredSourceScheme = null,
        bool allowDominantFallback = false)
    {
        if (_missingBaselineCalibration.TryGetValue(sourceBaseline.UniqueId, out string? missing))
            throw new InvalidOperationException($"Baseline '{sourceBaseline.Names[0]}' is unavailable because its importance matrix lacks '{missing}'.");

        using var db = new MagicQuantContext();
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var baselineDefinition = BaselineDefinitionResolver.ResolveRequiredDefinitionAsync(db, sourceBaseline)
            .GetAwaiter()
            .GetResult();

        var allRows = db.LearnedBaselineTensorQuants
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinition.Id &&
                        x.TensorGroupId == targetGroup.UniqueId)
            .OrderBy(x => x.TensorName)
            .ToList();

        if (allRows.Count == 0)
            return new Dictionary<string, string>(StringComparer.Ordinal);

        List<MQ.DB.Models.DbModels.LearnedBaselineTensorQuant> rows = allRows;

        if (preferredSourceScheme != null)
        {
            var preferred = allRows
                .Where(x => x.TensorWeightSchemeId == preferredSourceScheme.UniqueId)
                .ToList();

            if (preferred.Count > 0)
            {
                rows = preferred;
            }
            else if (!allowDominantFallback)
            {
                return new Dictionary<string, string>(StringComparer.Ordinal);
            }
        }

        if (rows.Count == 0)
            return new Dictionary<string, string>(StringComparer.Ordinal);

        if (rows.Select(x => x.TensorWeightSchemeId).Distinct().Count() > 1)
        {
            if (!allowDominantFallback)
                return new Dictionary<string, string>(StringComparer.Ordinal);

            var dominantSchemeId = rows
                .GroupBy(x => x.TensorWeightSchemeId)
                .OrderByDescending(g => g.Count())
                .ThenBy(g => g.Key)
                .Select(g => g.Key)
                .First();

            rows = rows.Where(x => x.TensorWeightSchemeId == dominantSchemeId).ToList();
        }

        var result = new Dictionary<string, string>(StringComparer.Ordinal);

        foreach (var row in rows)
        {
            var appliedSchemeName =
                NativePrecisionNormalization.NormalizeLearnedFinalQuantTypeForApplication(row.FinalQuantType);

            if (string.IsNullOrWhiteSpace(appliedSchemeName))
            {
                throw new InvalidOperationException(
                    $"Learned tensor mapping for tensor '{row.TensorName}' in group '{targetGroup.Name}' " +
                    $"returned an empty normalized scheme name. Observed FinalQuantType='{row.FinalQuantType}'.");
            }

            result[row.TensorName] = appliedSchemeName;
        }

        return result;
    }


    private List<ConcreteTensorOverride> ResolveConcreteTensorOverrides(
        IReadOnlyCollection<string> allTensorNames,
        List<RequestedTensorOverride> requestedOverrides)
    {
        if (requestedOverrides.Count == 0)
            return new List<ConcreteTensorOverride>();

        var nameSet = allTensorNames.ToHashSet(StringComparer.Ordinal);

        var missing = requestedOverrides
            .Where(x => !nameSet.Contains(x.TensorName))
            .ToList();

        if (missing.Count > 0)
        {
            throw new InvalidOperationException(
                $"Required learned tensor mappings were missing in source GGUF ({missing.Count} tensors). Examples: {string.Join(", ", missing.Take(10).Select(x => x.TensorName))}");
        }

        var lastWins = new Dictionary<string, RequestedTensorOverride>(StringComparer.Ordinal);
        foreach (var item in requestedOverrides)
            lastWins[item.TensorName] = item;

        return lastWins.Values
            .Select(x => new ConcreteTensorOverride
            {
                GroupName = x.GroupName,
                SchemeName = x.SchemeName,
                TensorName = x.TensorName
            })
            .OrderBy(x => x.TensorName, StringComparer.Ordinal)
            .ToList();
    }

    private async Task<GgufTensorReadResult> ReadTensorMetadataFromGgufAsync(string ggufPath, string workingDirectory)
    {
        return await _ggufMetadataReader.ReadAsync(ggufPath, workingDirectory);
    }


    internal async Task<SampleProcessingSummary> ProcessIsolationStageAsync(
        IReadOnlyCollection<RequiredSamplePlan> plans, StageProgressOptions progress, CancellationToken ct)
    {
        if (!Config.Current.Discovery.ResumeIsolation)
            return await ProcessHybridBatchAsync(plans, progress, ct);
        // Keep provider registration, baseline learning and anchor setup intact.
        var candidates = plans.Where(CanRestoreProbe).ToList();
        var current = await new HybridBenchmarkRepository().LoadReusableProbesAsync(
            candidates.Select(p => (TensorConfig)p.Quant), ct);
        var retained = candidates.Where(p => current.ContainsKey(TensorConfigIdentity.ToKey((TensorConfig)p.Quant))).ToHashSet();
        var pending = plans.Where(p => !retained.Contains(p)).ToList();
        AnsiConsole.WriteLine($"{progress.StageName}: restored {retained.Count}, pending {pending.Count}.");
        var remaining = await ProcessHybridBatchAsync(pending, new StageProgressOptions
        {
            StageName = progress.StageName, Total = pending.Count, ShowEta = progress.ShowEta,
            MinimumNonSkippedSamplesBeforeEta = progress.MinimumNonSkippedSamplesBeforeEta,
            CountSkippedForEta = progress.CountSkippedForEta
        }, ct);
        return new SampleProcessingSummary
        {
            Requested = plans.Count, Completed = remaining.Completed, Failed = remaining.Failed,
            Skipped = remaining.Skipped + retained.Count,
            Records = remaining.Records.Concat(retained.Select(p => new SampleProcessingRecord
                { Plan = p, State = SampleProcessState.Skipped, ModelName = GetHybridName(p.Quant) })).ToList()
        };
    }

    internal Task<bool> ReuseValidationMapAsync(HybridQuant source, HybridQuant target, CancellationToken ct) =>
        CloneEquivalentIsolationBenchmarkAsync(new() { Quant = source, Key = TensorConfigIdentity.ToKey((TensorConfig)source) },
            new() { Quant = target, Key = TensorConfigIdentity.ToKey((TensorConfig)target) }, ct);

    internal static bool CanRestoreProbe(RequiredSamplePlan plan) =>
        plan.Kind is RequiredSampleKind.GroupIsolationProbe or RequiredSampleKind.GroupIsolationContinuation &&
        !IsLearnableBaselineRun(plan.Quant);

    private Task<Dictionary<string,string>> BuildIsolationDeduplicationPlanAsync(
        IReadOnlyCollection<RequiredSamplePlan> plans, CancellationToken ct) =>
        GroupEquivalentRequestsAsync(plans, async plan =>
            Config.Current.Discovery.DeduplicateValidationMaps && plan.TargetGroupId == null
                ? await ResolveConstructionRequestKeyAsync(plan.Quant, ct)
                : await TryBuildIsolationEquivalenceKeyAsync(plan, ct));

    internal static async Task<Dictionary<string, string>> GroupEquivalentRequestsAsync(
        IReadOnlyCollection<RequiredSamplePlan> plans, Func<RequiredSamplePlan,Task<string?>> resolve)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        var firstBySignature = new Dictionary<string, string>(StringComparer.Ordinal);

        foreach (var plan in plans)
        {
            string? signature = await resolve(plan);
            if (string.IsNullOrWhiteSpace(signature))
            {
                result[plan.Key] = plan.Key;
                continue;
            }

            if (!firstBySignature.TryGetValue(signature, out var firstKey))
            {
                firstBySignature[signature] = plan.Key;
                result[plan.Key] = plan.Key;
                continue;
            }

            result[plan.Key] = firstKey;
            AnsiConsole.MarkupLine(
                $"[grey]Isolation dedupe planned:[/] {Markup.Escape(plan.Key)} -> {Markup.Escape(firstKey)}");
        }

        return result;
    }

    private async Task<string?> TryBuildIsolationEquivalenceKeyAsync(
        RequiredSamplePlan plan,
        CancellationToken ct)
    {
        if (plan.Kind != RequiredSampleKind.GroupIsolationProbe &&
            plan.Kind != RequiredSampleKind.GroupIsolationContinuation)
            return null;

        if (plan.TargetGroupId == null || string.IsNullOrWhiteSpace(plan.TestedCandidateCanonicalKey))
            return null;

        await using var db = new MagicQuantContext();
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();
        var normalizedCanonicalKey = BaselineDefinitionResolver.NormalizeCanonicalKey(plan.TestedCandidateCanonicalKey);
        var baselineDefinitionId = await db.BaselineQuantDefinitions
            .AsNoTracking()
            .Where(x => (x.ArchitectureFamilyId == architectureFamilyId || x.ArchitectureFamilyId == null) &&
                        x.NormalizedCanonicalKey == normalizedCanonicalKey)
            .OrderByDescending(x => x.ArchitectureFamilyId.HasValue)
            .Select(x => (int?)x.Id)
            .FirstOrDefaultAsync(ct);
        if (!baselineDefinitionId.HasValue)
            return null;

        var rows = await db.LearnedBaselineTensorQuants
            .AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId &&
                        x.TensorGroupProfileId == tensorGroupProfileId &&
                        x.BaselineQuantDefinitionId == baselineDefinitionId.Value)
            .Where(x => x.TensorGroupId == plan.TargetGroupId.Value)
            .OrderBy(x => x.TensorName)
            .Select(x => new { x.TensorName, x.FinalQuantType })
            .ToListAsync(ct);

        if (rows.Count == 0)
            return null;

        var sb = new StringBuilder();
        sb.Append("group=").Append(plan.TargetGroupId.Value).Append('|');
        foreach (var row in rows)
        {
            sb.Append(row.TensorName).Append('=')
                .Append(NormalizeLearnedIsolationQuantToken(row.FinalQuantType))
                .Append(';');
        }

        return sb.ToString();
    }

    private static string NormalizeLearnedIsolationQuantToken(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return string.Empty;

        return value.Trim().Replace(" ", string.Empty).Replace("-", "_").ToUpperInvariant();
    }

    internal async Task<string> ResolveConstructionRequestKeyAsync(HybridQuant quant, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        string nativePath = await EnsureBaseModelFileAsync();
        string physicalSource = await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(nativePath, ct);
        var inputs = new
        {
            Source = InactiveMtp.Current?.Source ?? MtpSourceMigration.For(physicalSource)?.Previous ?? physicalSource,
            Cache.CurrentTensorGroupProfileFingerprintHash, Cache.ActiveImatrixIdentityHash,
            Config.FreezeFormats, Config.FreezeTensorNames, Config.Current.Source.StrictExternalFreezeFormats,
            Authoritative = Config.Current.Source.GgufPath != null, Imatrix = ShouldApplyImatrix(quant),
            quant.BaseQuant.CanonicalKey, quant.BaseQuant.QuantizeBaseArgumentName,
            Groups = quant.Tensors.Select(t => new { t.TGroup.Name, t.OverrideMode,
                Donor = t.CandidateBaseline?.CanonicalKey, Exact = t.ExactTensorScheme?.Names.FirstOrDefault() }),
            Patterns = TReg.All.Select(g => new { g.Name, g.Tensors }), Exceptions = TReg.GetBaseQuantExceptionPatterns(),
            Learned = await BenchmarkEvidenceService.LearnedRecipeInputsAsync(quant, ct)
        };
        return await DerivedEvidenceCache.GetAsync("concrete-request-v1", inputs, async () =>
        {
            var metadata = await _ggufMetadataReader.ReadAsync(nativePath, _paths.GgufDir, ct,
                freezeFormats: Config.FreezeFormats, freezeTensorNames: OriginalGroups.ProtectedNames(quant), fingerprintProtectedPayloads: false, readProtectedOptions: true, reuseUnchangedDirectory: true);
            var overrides = ResolveConcreteTensorOverrides(metadata.TensorNames,
                BuildRequestedTensorOverrides(quant, metadata.TensorNames));
            var competitive = ApplyRecipeProtection(metadata, quant, overrides, Config.Current.Source.GgufPath != null);
            if (ShouldApplyLearnedBaseCarrierBlanket(quant) && overrides.Count != metadata.TensorNames.Count)
                throw new InvalidOperationException("Restoration requires a complete learned tensor map.");

            return BenchmarkEvidenceService.HashJson(new
            {
                argument = ResolveQuantizeBaseArgument(quant, overrides),
                imatrix = ShouldApplyImatrix(quant),
                requantize = competitive.Count != 0,
                tensors = overrides.OrderBy(x => x.TensorName, StringComparer.Ordinal)
                    .Select(x => new { x.TensorName, x.SchemeName }).ToArray()
            });
        }, ct);
    }

    private async Task<bool> CloneEquivalentIsolationBenchmarkAsync(
        RequiredSamplePlan sourcePlan,
        RequiredSamplePlan duplicatePlan,
        CancellationToken ct)
    {
        var sourceIdentity = await ResolveBenchmarkIdentityAsync(sourcePlan.Quant, ct);
        if (sourceIdentity.BenchmarkId == null)
            return false;

        await using var db = new MagicQuantContext();
        var scopedAiModelHashId = await ResolveCurrentScopedAiModelHashIdOrNullAsync(db, ct);
        if (scopedAiModelHashId == null)
            return false;

        var sourceBench = await db.AiBenchmarks
            .Include(x => x.CategorBenchmarks)
            .FirstOrDefaultAsync(x => x.Id == sourceIdentity.BenchmarkId.Value, ct);

        var duplicateLookup = BuildTensorLookup(duplicatePlan.Quant);
        var duplicateCombo = await db.TensorCombos.FirstOrDefaultAsync(x =>
            x.BaseQuant == duplicateLookup.BaseQuant &&
            x.Embeddings == duplicateLookup.Embeddings &&
            x.LmHead == duplicateLookup.LmHead &&
            x.AttnQ == duplicateLookup.AttnQ &&
            x.AttnKV == duplicateLookup.AttnKV &&
            x.AttnOutput == duplicateLookup.AttnOutput &&
            x.FfnUpGate == duplicateLookup.FfnUpGate &&
            x.FfnDown == duplicateLookup.FfnDown &&
            x.MoeExperts == duplicateLookup.MoeExperts &&
            x.MoeRouter == duplicateLookup.MoeRouter, ct);

        if (duplicateCombo == null)
        {
            duplicateCombo = new TensorCombo(duplicateLookup);
            db.TensorCombos.Add(duplicateCombo);
            await db.SaveChangesAsync(ct);
        }

        var benchmarkAiModelHashId = scopedAiModelHashId.Value;
        var imatrixDefinitionId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(
            db,
            benchmarkAiModelHashId,
            createIfMissing: true,
            ct);

        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();

        var existing = await db.AiBenchmarks
            .FirstOrDefaultAsync(x => x.ArchitectureFamilyId == architectureFamilyId &&
                                      x.TensorGroupProfileId == tensorGroupProfileId &&
                                      x.AiModelHashId == benchmarkAiModelHashId &&
                                      x.ImatrixDefinitionId == imatrixDefinitionId &&
                                      x.TensorComboId == duplicateCombo.Id, ct);

        if (existing != null)
        {
            var current = await BenchmarkEvidenceService.ReadCurrentAsync(duplicatePlan.Quant, existing.EvidenceIdentityHash, ct);
            return current is { } measured && (!SourcePreservationResourceReceipt.RequiredForDiscovery ||
                await SourcePreservationResourceReceipt.TryReadAsync(measured.BenchmarkDirectory, measured.Result, ct) != null);
        }

        if (sourceBench == null || await BenchmarkEvidenceService.ReadCurrentAsync(
            sourcePlan.Quant, sourceBench.EvidenceIdentityHash, ct) is not { } source ||
            source.Result.Evidence is not { } sourceEvidence) return false;
        string sourceDir = source.BenchmarkDirectory;
        var sourceResult = source.Result;

        // The learned group signature is only a proposal. Compare the complete
        // protected command maps, independently of the live evaluation contract.
        string sourceMap = await ResolveConstructionRequestKeyAsync(sourcePlan.Quant, ct);
        string targetMap = await ResolveConstructionRequestKeyAsync(duplicatePlan.Quant, ct);
        if (sourceMap != targetMap) return false;

        string duplicateDir = _paths.GetBenchmarkDir(GetHybridName(duplicatePlan.Quant));
        var duplicateEvidence = await BenchmarkEvidenceService.CreateAsync(duplicatePlan.Quant, string.Empty,
            duplicateDir, GetBaseLogitsDirectory(), sourceEvidence.Domains.Keys.ToArray(),
            sourceEvidence.TokenTarget, sourceEvidence.SaveLogits,
            sourceEvidence.AllowIndependentGpuTopology, ct);
        if (!await BenchmarkEvidenceService.BindEquivalentMeasurementAsync(sourceEvidence, duplicateEvidence, sourceDir, duplicateDir, ct))
            return false;
        SourcePreservationResourceReceipt? duplicateResource = null;
        if (Config.FreezeTensorNames.Length > 0 &&
            await SourcePreservationResourceReceipt.TryReadAsync(sourceDir, sourceResult, ct) is { } sourceResource)
        {
            var equivalentResult = new BenchmarkResult
            {
                Evidence = duplicateEvidence,
                ModelSizeBytes = sourceResult.ModelSizeBytes
            };
            duplicateResource = sourceResource.ForEquivalentMeasurement(sourceResult, equivalentResult);
        }

        if (SourcePreservationResourceReceipt.RequiredForDiscovery && duplicateResource == null)
            return false;

        sourceResult.Evidence = duplicateEvidence;
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(duplicateDir, ct);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(duplicateDir, "isolation-alias.json"), new
        {
            Version = 1, EffectiveRequest = sourceMap, Source = sourcePlan.Key, Target = duplicatePlan.Key,
            SourceEvidence = sourceEvidence.IdentityHash, TargetEvidence = duplicateEvidence.IdentityHash,
            sourceEvidence.ExecutionPolicyHash, sourceEvidence.SelectedGraph, sourceEvidence.ModelSha256
        }, ct);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(duplicateDir, "bench_metrics.json"), sourceResult, ct);
        if (duplicateResource != null)
            await BenchmarkEvidenceService.AtomicWriteAsync(
                Path.Combine(duplicateDir, SourcePreservationResourceReceipt.FileName), duplicateResource, ct);

        var clonedBenchmark = new AiBenchmark
        {
            Id = Guid.NewGuid(),
            ArchitectureFamilyId = architectureFamilyId,
            TensorGroupProfileId = tensorGroupProfileId,
            Ngl = sourceBench.Ngl,
            SizeBytes = sourceBench.SizeBytes,
            TokensPerSecond = sourceBench.TokensPerSecond,
            EvidenceIdentityHash = duplicateEvidence.IdentityHash,
            TensorComboId = duplicateCombo.Id,
            AiModelHashId = benchmarkAiModelHashId,
            ImatrixDefinitionId = imatrixDefinitionId
        };
        db.AiBenchmarks.Add(clonedBenchmark);

        var clonedCategories = sourceBench.CategorBenchmarks
            .Select(x => new CategoryBenchmark
            {
                Id = Guid.NewGuid(),
                AiBenchmarkId = clonedBenchmark.Id,
                Category = x.Category,
                Kld = x.Kld,
                Ppl = x.Ppl,
                PplError = x.PplError
            })
            .ToList();
        db.AddRange(clonedCategories);

        db.QuantizationRuns.Add(new QuantizationRun
        {
            Id = Guid.NewGuid(),
            ArchitectureFamilyId = architectureFamilyId,
            TensorGroupProfileId = tensorGroupProfileId,
            AiModelHashId = benchmarkAiModelHashId,
            ImatrixDefinitionId = imatrixDefinitionId,
            TensorComboId = duplicateCombo.Id,
            AiBenchmarkId = clonedBenchmark.Id,
            StartedUtc = DateTime.UtcNow,
            CompletedUtc = DateTime.UtcNow,
            DurationMs = 0,
            Succeeded = true,
            Error = $"Cloned from equivalent isolation benchmark '{sourcePlan.Key}'.",
            OutputModelPath = null
        });

        foreach (var cat in clonedCategories)
        {
            db.BenchmarkRuns.Add(new BenchmarkRun
            {
                Id = Guid.NewGuid(),
                ArchitectureFamilyId = architectureFamilyId,
                TensorGroupProfileId = tensorGroupProfileId,
                AiModelHashId = benchmarkAiModelHashId,
                ImatrixDefinitionId = imatrixDefinitionId,
                TensorComboId = duplicateCombo.Id,
                AiBenchmarkId = clonedBenchmark.Id,
                CategoryBenchmarkId = cat.Id,
                Category = cat.Category,
                StartedUtc = DateTime.UtcNow,
                CompletedUtc = DateTime.UtcNow,
                DurationMs = 0,
                Succeeded = true,
                Error = $"Cloned from equivalent isolation benchmark '{sourcePlan.Key}'."
            });
        }

        await db.SaveChangesAsync(ct);

        AnsiConsole.MarkupLine(
            $"[green]Isolation dedupe clone:[/] {Markup.Escape(duplicatePlan.Key)} reused benchmark data from {Markup.Escape(sourcePlan.Key)}");
        return true;
    }

    internal static bool EquivalentConcreteRecipes(string firstBase, IEnumerable<KeyValuePair<string, string>> first,
        string secondBase, IEnumerable<KeyValuePair<string, string>> second)
        => string.Equals(firstBase, secondBase, StringComparison.Ordinal) &&
           first.OrderBy(x => x.Key, StringComparer.Ordinal).ThenBy(x => x.Value, StringComparer.Ordinal)
               .SequenceEqual(second.OrderBy(x => x.Key, StringComparer.Ordinal).ThenBy(x => x.Value, StringComparer.Ordinal));

    // ----------------------------------------------------------------
    // Internal DTOs
    // ----------------------------------------------------------------

    private static readonly Regex TensorLogLineRegex = new(
        @"\]\s+(?<tensor>[^\s]+)\s+-\s+\[[^\]]+\],\s+type\s*=\s*(?<type>[^\s,]+)(?:.*?converting to\s+(?<convert>[^\s,]+))?",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static string NormalizeQuantName(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return "UNKNOWN";

        string token = CanonicalizeQuantToken(value);

        if (QuantAliasLookup.Value.TryGetValue(token, out var canonical))
            return canonical;

        return token;
    }

    private static Dictionary<string, string> BuildQuantAliasLookup()
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);

        foreach (var scheme in TensorWeightScheme.All)
        {
            if (scheme.Names.IsDefaultOrEmpty)
                continue;

            string canonical = scheme.Names[0];

            foreach (var alias in scheme.Names)
            {
                string token = CanonicalizeQuantToken(alias);

                if (!map.TryAdd(token, canonical))
                {
                    if (!string.Equals(map[token], canonical, StringComparison.Ordinal))
                    {
                        throw new InvalidOperationException(
                            $"Quant alias collision detected for token '{token}'. Existing='{map[token]}', New='{canonical}'.");
                    }
                }
            }
        }

        return map;
    }

    private static string CanonicalizeQuantToken(string value)
    {
        return value
            .Trim()
            .Replace("-", "_")
            .Replace(" ", string.Empty)
            .ToUpperInvariant();
    }

    private static bool IsHighPrecisionType(string value)
    {
        string normalized = NormalizeQuantName(value);
        return normalized is "BF16" or "F16" or "F32";
    }

    private sealed class PreparedExternalBaselineBuild
    {
        public bool DuplicateCompetitiveRecipe { get; init; }
        public bool LearningTruthPersisted { get; set; }
        public string? ConstructionIdentity { get; init; }
        public required string NativeSourcePath { get; init; }
        public required IReadOnlyDictionary<string, string> NormalizedOverrides { get; init; }
        public Dictionary<string, LearnedTensorTruth>? TruthByTensor { get; set; }
        public IReadOnlyDictionary<string, TensorGroupingResult>? GroupedByTensor { get; set; }
        public IReadOnlyCollection<string>? AllTensorNamesInDownloadedArtifact { get; set; }
        public IReadOnlyList<TensorGroupingAuditIssue>? AmbiguousGroupingRows { get; set; }
        public IReadOnlyList<string>? UnresolvedTensorNames { get; set; }
        public IReadOnlyList<TensorGroupingAuditIssue>? BaseQuantExceptionRows { get; set; }
        public TensorTruthVerificationResult? Verification { get; set; }
        public bool HasPreparedLearningTruth { get; set; }
    }

    private Task<QuantizationExecutionReport?> TryReconstructQualifiedFallbackAsync(
        QuantizationExecutionReport? prepared, ScratchArtifactLease lease, CancellationToken ct) =>
        TryReconstructQualifiedFallbackAsync(prepared, lease.GgufPath, lease.LeaseDirectory, lease.PrimaryLogPath, ct);

    private async Task<QuantizationExecutionReport?> TryReconstructQualifiedFallbackAsync(
        QuantizationExecutionReport? prepared, string outputPath, string workingDirectory, string logPath, CancellationToken ct)
    {
        if (_tensorInventory == null || prepared == null)
            return null;
        string? expected = prepared.SelectedConstructionProof?.StandaloneArtifactSha256;
        string? recipeSha = prepared.PreparedCalibratedRecipe?.Sha256 ??
            (expected != null ? prepared.SelectedGraph?.Load.RecipeSha256 : null);
        if (recipeSha == null)
            return null;

        IndexedTensorSource artifact;
        GgufTensorReadResult metadata;
        try
        {
            (artifact, metadata) = await new TensorRecipeExporter(_python, _tensorInventory)
                .ExportWithMetadataAsync(recipeSha, outputPath, workingDirectory, ct,
                    scratchWriterHeld: true, expectedArtifactSha256: expected, nativeMetadata: prepared.PreparedNativeMetadata,
                    protectedNames: prepared.PreparedSourceMetadata?.ProtectedTensors.Keys);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException)
        {
            if (prepared.RequiresExactGraphReconstruction) throw;
            AnsiConsole.WriteLine($"Graph assembly unavailable for {recipeSha}: {ex.Message}");
            return null;
        }

        var footprint = prepared.PreparedSourceMetadata is { } sourceMetadata
            ? await VerifyProtectedOutputAsync(sourceMetadata, outputPath, workingDirectory, logPath, ct, metadata)
            : prepared.SourcePreservationFootprint;
        var identity = StandaloneTensorIdentity.Create(artifact, metadata);
        await BenchmarkEvidenceService.AtomicWriteAsync(logPath + ".tensor-graph.json",
            new { Recipe = recipeSha, Artifact = artifact.Sha256, Route = expected != null ? "qualified-ordinary" : "calibrated-ordinary" }, ct);
        AnsiConsole.WriteLine("Assembled an exact tensor recipe into a standalone GGUF.");
        return new QuantizationExecutionReport
        {
            LogPath = logPath,
            ResolvedOverrides = prepared.ResolvedOverrides,
            CalibrationNormalization = prepared.CalibrationNormalization,
            SourcePreservationFootprint = footprint,
            ExportRecipe = recipeSha,
            MigratedFromRecipe = prepared.MigratedFromRecipe,
            OutputMetadata = metadata,
            StandaloneIdentity = identity,
            ConstructionIdentity = prepared.ConstructionIdentity,
            NativeInvocation = prepared.NativeInvocation,
        };
    }

    private async Task TryPrepareProductionGraphScoringAsync(QuantizationExecutionReport report, TensorRecipe recipe,
        IReadOnlyDictionary<string, string> donors, NativeTensorMetadata nativeMetadata,
        string workingDirectory, CancellationToken ct)
    {
        // Declining selected scoring must leave the already prepared recipe available to the ordinary loader.
        try
        {
            var selected = await _tensorGraphBuilder!.PrepareSelectedAsync(recipe, workingDirectory, ct,
                preferredDonors: donors, nativeMetadata: nativeMetadata);
            if (selected.Layout.ProjectedMetadataSha256 is not { } metadataSha256 ||
                await BenchmarkEvidenceService.HashGraphInputAsync(nativeMetadata.Path, ct) != nativeMetadata.Sha256)
                return;
            var exactNames = Config.ExactSourceComponentTensorNames;
            report.SourcePreservationFootprint = exactNames.Length == 0 ? null : ModelResourceFootprint.MeasureRecipe(
                selected.Layout, recipe, ModelResourceFootprint.ResolveExactSourceComponent(report.PreparedSourceMetadata!, exactNames));
            report.SelectedGraph = selected;
            report.SelectedBaselineRecipe = recipe;
            report.ProductionGraph = new ProductionGraphConstruction(recipe.PrimarySourceSha256, metadataSha256,
                report.NativeInvocation!);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or JsonException)
        {
            AnsiConsole.WriteLine($"Selected composition unavailable ({ex.GetType().Name}). Scoring the prepared recipe as a standalone.");
        }
    }

    private async Task<BenchmarkResult> MeasurePairedCompositionControlAsync(HybridQuant quant,
        QuantizationExecutionReport prepared, string benchmarkDirectory, string logitsDirectory,
        BenchmarkEvidenceManifest selectedEvidence,
        (TensorGraphEvaluationContract Route, GraphPositionTrace Trace)? exactControl, CancellationToken ct)
    {
        var recipe = prepared.PreparedCalibratedRecipe
            ?? throw new InvalidDataException("The discovery control requires the selected composition recipe.");
        if (_tensorGraphBuilder != null && prepared.SelectedClassCandidate is { } candidate &&
            prepared.SelectedGraph is { } selected &&
            Config.Current.Source.SelectedGraphClassQualificationPath is string classPath)
        {
            var manifest = await SelectedGraphClassManifest.ReadAsync(classPath, ct);
            var witness = manifest.FindStandaloneControl(recipe, candidate);
            string? retained = witness == null ? null :
                await _tensorGraphBuilder.TryResolveVerifiedStandaloneAsync(witness.Pair, recipe, ct, selected.Layout.SerializedBytes);
            if (retained == null && exactControl != null && candidate.ClassSha256 == manifest.Identify() &&
                prepared.PreparedNativeMetadata is { } nativeMetadata)
                retained = await _tensorGraphBuilder.TryResolveExactCompositionStandaloneAsync(recipe, selected.Layout,
                    Path.GetDirectoryName(nativeMetadata.Path)!, ct);
            if (retained != null)
            {
                AnsiConsole.WriteLine("Using the independently verified standalone for the fresh paired control.");
                return await _benchmarker.VerifyStandaloneFinalistAsync(quant, retained, benchmarkDirectory,
                    logitsDirectory, selectedEvidence, ct, verifiedGraphRecipe: recipe.Sha256, discoveryControl: true,
                    exactControl: exactControl);
            }
        }
        await using var lease = await _scratchStorage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
            GenerateHybridName(quant) + "-paired-control", ct: ct);
        await _cpuQuantLock.WaitAsync(ct);
        try
        {
            if (await TryReconstructQualifiedFallbackAsync(prepared, lease, ct) == null)
                throw new InvalidDataException("The discovery control could not assemble its verified standalone.");
        }
        finally
        {
            _cpuQuantLock.Release();
        }
        await lease.PublishForEvaluationAsync(ct);
        return await _benchmarker.VerifyStandaloneFinalistAsync(quant, lease.GgufPath, benchmarkDirectory,
            logitsDirectory, selectedEvidence, ct, verifiedGraphRecipe: recipe.Sha256, discoveryControl: true,
            exactControl: exactControl);
    }

    private sealed class QuantizationExecutionReport
    {
        public string LogPath { get; set; } = string.Empty;
        public CalibrationNormalizedRecipe? CalibrationNormalization { get; set; }
        public List<ConcreteTensorOverride> ResolvedOverrides { get; set; } = new();
        public ModelResourceFootprint? SourcePreservationFootprint { get; set; }
        public GgufTensorReadResult? OutputMetadata { get; init; }
        public string? ExportRecipe { get; init; }
        public string? MigratedFromRecipe { get; init; }
        public StandaloneTensorIdentity? StandaloneIdentity { get; set; }
        public QualifiedGraphConstruction? ConstructionIdentity { get; set; }
        public NativeConstructionInvocation? NativeInvocation { get; set; }
        public (SelectedTensorGraphLoad Load, TensorRecipeLayout Layout)? SelectedGraph { get; set; }
        public IEnumerable<string>? SelectedRecipeTypes { get; init; }
        public TensorRecipe? SelectedBaselineRecipe { get; set; }
        public TensorRecipe? PreparedCalibratedRecipe { get; set; }
        public bool RequiresExactGraphReconstruction { get; set; }
        public GgufTensorReadResult? PreparedSourceMetadata { get; set; }
        public NativeTensorMetadata? PreparedNativeMetadata { get; set; }
        public SelectedGraphClassCandidate? SelectedClassCandidate { get; set; }
        public ProductionGraphConstruction? ProductionGraph { get; set; }
        public QualifiedGraphConstruction? SelectedConstructionProof { get; set; }
        public string? RetainedProbePath { get; set; }
    }

    private sealed class RequestedTensorOverride
    {
        public string GroupName { get; set; } = string.Empty;
        public string TensorName { get; set; } = string.Empty;
        public string SchemeName { get; set; } = string.Empty;
    }

    internal sealed class ConcreteTensorOverride
    {
        public bool IsProtected { get; init; }
        public bool RequiresExactName { get; init; }
        public string TensorName { get; set; } = string.Empty;
        public string SchemeName { get; set; } = string.Empty;
        public string GroupName { get; set; } = string.Empty;
    }

    // ----------------------------------------------------------------
    // Naming helpers
    // ----------------------------------------------------------------

    private static string ResolveBaseName(BaselineQuants b)
    {
        if (b.Names.IsDefaultOrEmpty)
            throw new InvalidOperationException($"BaselineQuants '{b.UniqueId}' has no Names.");

        return b.Names[0];
    }

    private static string ResolveSchemeName(TensorWeightScheme s)
    {
        if (s.Names.IsDefaultOrEmpty)
            throw new InvalidOperationException($"TensorWeightScheme '{s.UniqueId}' has no Names.");

        return s.Names[0];
    }

    public string GenerateHybridName(HybridQuant quant) => GetHybridName(quant);

    public static string GetHybridName(HybridQuant quant)
    {
        string modelName = new DirectoryInfo(Cache.ModelDirectory!).Name;
        string baseName = ResolveBaseName(quant.BaseQuant);

        var effectiveTensors = quant.Tensors?
            .Where(t => t?.TGroup != null)
            .ToList();

        if (effectiveTensors == null || effectiveTensors.Count == 0)
            return $"{modelName}-{baseName}";

        var grouped = effectiveTensors
            .Select(t =>
            {
                t.ValidateOrThrow();

                string typeName = t.OverrideMode switch
                {
                    HybridTensorOverrideMode.LearnedBaselineCandidate => t.CandidateBaseline!.Names[0],
                    HybridTensorOverrideMode.ExactTensorScheme => ResolveSchemeName(t.ExactTensorScheme!),
                    _ => throw new InvalidOperationException($"Unknown override mode '{t.OverrideMode}'.")
                };

                return new
                {
                    Type = typeName,
                    Code = t.TGroup.ShortCode
                };
            })
            .GroupBy(x => x.Type)
            .Select(g => new
            {
                Type = g.Key,
                Codes = g.Select(x => x.Code)
                    .OrderBy(c => GetOrder(c))
                    .ToArray()
            })
            .OrderBy(x => GetOrder(x.Codes.FirstOrDefault()))
            .ToList();

        var nameParts = new List<string>(grouped.Count);

        foreach (var group in grouped)
        {
            string codeStr = new string(group.Codes);
            string quantStr = SimplifyQuant(group.Type);
            nameParts.Add($"{codeStr}-{quantStr}");
        }

        string suffix = string.Join("-", nameParts);
        return $"{modelName}-{baseName}-{suffix}";
    }

    private static int GetOrder(char c)
    {
        return "EHQKOUDXR".IndexOf(c);
    }

    private static string SimplifyQuant(string quant)
    {
        return quant.Replace("_", "")
            .Replace("BF16", "B16")
            .Replace("F16", "F16")
            .Replace("F32", "F32");
    }

    internal static string? FindMissingImportanceTensor(string diagnostic)
    {
        var match = System.Text.RegularExpressions.Regex.Match(diagnostic,
            @"Missing importance matrix for tensor ([A-Za-z0-9_.-]+)",
            System.Text.RegularExpressions.RegexOptions.CultureInvariant);
        return match.Success ? match.Groups[1].Value : null;
    }

    private static async Task RecordMeasuredCalibrationNormalizationAsync(QuantizationExecutionReport? construction,
        BenchmarkResult result, string directory, CancellationToken ct)
    {
        if (construction?.CalibrationNormalization is { } normalization && result.Evidence is { } evidence)
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, CalibrationNormalizedRecipe.FileName),
                normalization with { MeasurementIdentity = evidence.IdentityHash }, ct);
    }

    private void ThrowMissingCalibration(HybridQuant quant, string tensor)
    {
        if (IsLearnableBaselineRun(quant))
            _missingBaselineCalibration.TryAdd(quant.BaseQuant.UniqueId, tensor);
        PipelineTrace.Event("graph.calibration-unavailable", new { tensor, baseline = quant.BaseQuant.CanonicalKey });
        throw new InvalidOperationException(
            $"The active importance matrix lacks '{tensor}' for baseline '{quant.BaseQuant.Names[0]}'. The existing matrix was preserved.");
    }

    private sealed class LoggedProcessResult
    {
        public int ExitCode { get; init; }
        public string StdOut { get; init; } = string.Empty;
        public string StdErr { get; init; } = string.Empty;
    }

    private async Task<LoggedProcessResult> RunLoggedProcessAsync(
        ProcessStartInfo psi, string? logPath, CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (_physicalQuantizationLimit is int maximum)
        {
            int request = ReservePhysicalQuantization(ref _physicalQuantizations, maximum);
            AnsiConsole.WriteLine($"Physical quantization request {request}/{maximum}.");
        }
        using var build = PipelineTrace.Begin("native.quantization-build");
        var result = await new MagicQuant.Runtime.ProcessRunner().RunAsync(psi, logPath,
            (line, _) => { if (Cache.VerboseProcessOutput) AnsiConsole.WriteLine(line); }, ct);
        build?.SetOutcome(new { exitCode = result.ExitCode });
        return new LoggedProcessResult { ExitCode = result.ExitCode, StdOut = result.StdOut, StdErr = result.StdErr };
    }

    internal static int ReservePhysicalQuantization(ref int consumed, int maximum)
    {
        int index;
        do
        {
            index = Volatile.Read(ref consumed);
            if (index >= maximum)
                throw new InvalidOperationException($"Physical quantization limit exhausted ({maximum} native requests).");
        } while (Interlocked.CompareExchange(ref consumed, index + 1, index) != index);
        return index + 1;
    }
}
