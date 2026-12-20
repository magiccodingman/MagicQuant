using MagicQuant.Runtime;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using MagicQuant.Helpers;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Microsoft.EntityFrameworkCore;
using Spectre.Console;

namespace MagicQuant.Services;

public class BenchmarkService
{
    private readonly LlamaBinaries _bins;
    private readonly GgufMetadataReader _ggufMetadataReader;
    public readonly PythonManager _pyManager;

    private static readonly string[] BaseDomains = { "general", "code", "math" };
    private static readonly string[] SampleDomains = { "general" };

    private static readonly string[] OomMarkers =
    {
        "out of memory",
        "cudamalloc failed",
        "unable to allocate cuda",
        "try reducing --n-gpu-layers",
        "cannot fulfill margin",
        "failed to fit params",
        "cuda error"
    };

    private static readonly int[] LegacyNglFallbacks = { 35, 30, 24, 20, 16, 12, 8, 4 };

    // Version 4 adds measured shared/independent GPU topology profiles, per-device Q8
    // anchors, exact model-layer ceilings, and the llama.cpp binary fingerprint.
    private const int DynamicProbeSchemaVersion = 4;
    private const int PplCharsPerTokenEstimate = 4;
    internal const string GeneralPplDatasetId = "Salesforce/wikitext";
    internal const string MathPplDatasetId = "openai/gsm8k";

    // ----------------------------------------------------------------
    // Static execution-plan state
    // ----------------------------------------------------------------

    private static readonly SemaphoreSlim PlanInitLock = new(1, 1);
    private static readonly object SlotSync = new();

    private static BenchmarkExecutionPlan? _currentPlan;
    private static string? _currentPlanLazyMode;
    private static int? _currentPlanOffloadCap;
    private static string _currentPlanLoadIdentity = string.Empty;
    private static string LoadIdentity => BenchmarkCommands.WithLoadIdentity(string.Empty, Config.Current.Hardware);
    private static string PlanLoadIdentity => BenchmarkCommands.WithInheritedRocmBlasIdentity(LoadIdentity);
    private static string _currentPlanQuantizationKey = "Q8_0";
    private static GpuResourceScheduler _resourceScheduler = new();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(string Class, bool WitnessRecipe), byte> _verifiedClassSamples = new();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, byte> _suspendedCompositionClasses = new();
    private SameDeviceGpuAdmission? _selectedPreparationAdmission;


    internal static string CurrentExecutionPlanFingerprint()
    {
        lock (SlotSync)
        {
            string? mode = Config.Current.Hardware.BenchmarkLazyMode;
            string plan = _currentPlan == null || _currentPlanLazyMode != mode ||
                          _currentPlanOffloadCap != Config.Current.Hardware.BenchmarkMaxOffloadLayers ||
                          _currentPlanLoadIdentity != PlanLoadIdentity
                ? "undiscovered" : _currentPlan.MeasurementFingerprint();
            plan += RocmPlacementIdentity();
            if (Config.Current.Hardware.RequireLazyComponentPlacement)
            {
                plan += "|require-lazy-component-v1";
                if (Config.Current.Discovery.ExactSourceComponentTensorNames != null)
                    plan += $"|lazy-component-names:{BenchmarkEvidenceService.HashJson(Config.ExactSourceComponentTensorNames)}";
            }
            if (UsesMeasuredComponentOffloadLimit())
                plan += "|measured-component-offload-v1";
            return WithOffloadCapIdentity(BenchmarkCommands.WithPlacementIdentity(
                    BenchmarkCommands.WithInheritedRocmBlasIdentity(plan + LoadIdentity), mode),
                Config.Current.Hardware.BenchmarkMaxOffloadLayers);
        }
    }

    public int CurrentParallelSlotCount
    {
        get
        {
            lock (SlotSync)
            {
                if (_currentPlan == null)
                    return 1;

                return Math.Max(
                    1,
                    Math.Max(_currentPlan.SharedProfile.Slots.Count, _currentPlan.IndependentProfile.Slots.Count));
            }
        }
    }

    internal int CurrentPreparationLookahead
    {
        get
        {
            int ordinarySlots = CurrentParallelSlotCount;
            var qualified = Volatile.Read(ref _selectedPreparationAdmission);
            if (qualified == null || _suspendedCompositionClasses.ContainsKey(qualified.Cohort) ||
                qualified.ReadAvailableBytes() is not ulong available)
                return ordinarySlots;

            // Preparation is bounded independently of actual evaluator admission.
            // The scheduler rechecks live fit and every outstanding reservation.
            ulong slots = Math.Min((ulong)qualified.MaximumSlots, available / qualified.ReservedBytes);
            if (qualified.ReservedHostBytes > 0)
                slots = Math.Min(slots, (qualified.ReadAvailableHostBytes?.Invoke() ?? 0) / qualified.ReservedHostBytes);
            return Math.Max(ordinarySlots, (int)slots);
        }
    }

    // ----------------------------------------------------------------
    // Construction
    // ----------------------------------------------------------------

    public BenchmarkService(PythonManager pyManager)
    {
        _bins = new LlamaBinaries(Cache.LlamaRoot);
        _bins.ValidateBenchmarkTools();
        _pyManager = pyManager;
        _ggufMetadataReader = new GgufMetadataReader(pyManager);
    }

    // ----------------------------------------------------------------
    // Execution-plan discovery
    // ----------------------------------------------------------------

    public async Task EnsureExecutionPlanAsync(
        string q8ModelPath,
        int discoveryTokenTarget = 8192,
        string quantizationKey = "Q8_0",
        bool forceRediscovery = false,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        await EnsureDynamicExecutionPlanAsync(
            q8ModelPath: q8ModelPath,
            nativeModelPath: q8ModelPath,
            q8QuantizationKey: quantizationKey,
            nativeQuantizationKey: quantizationKey,
            discoveryTokenTarget: discoveryTokenTarget,
            forceRediscovery: forceRediscovery,
            ct: ct);
    }

    public async Task EnsureDynamicExecutionPlanAsync(
        string q8ModelPath,
        string nativeModelPath,
        string q8QuantizationKey = "Q8_0",
        string nativeQuantizationKey = "BF16",
        int discoveryTokenTarget = 8192,
        bool forceRediscovery = false,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(q8ModelPath))
            throw new ArgumentException("Q8 model path was null or empty.", nameof(q8ModelPath));
        if (string.IsNullOrWhiteSpace(nativeModelPath))
            throw new ArgumentException("Native model path was null or empty.", nameof(nativeModelPath));
        if (string.IsNullOrWhiteSpace(q8QuantizationKey))
            throw new ArgumentException("Quantization key was null or empty.", nameof(q8QuantizationKey));

        string normalizedPath = Path.GetFullPath(q8ModelPath);
        string normalizedNativePath = Path.GetFullPath(nativeModelPath);
        string normalizedQuantizationKey = q8QuantizationKey.Trim().ToUpperInvariant();
        string normalizedNativeQuantizationKey = nativeQuantizationKey.Trim().ToUpperInvariant();

        if (!forceRediscovery &&
            _currentPlan != null &&
            _currentPlanLazyMode == Config.Current.Hardware.BenchmarkLazyMode &&
            _currentPlanOffloadCap == Config.Current.Hardware.BenchmarkMaxOffloadLayers &&
            _currentPlanLoadIdentity == PlanLoadIdentity &&
            string.Equals(_currentPlanQuantizationKey, normalizedQuantizationKey, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(_currentPlan.PlanModelPath, normalizedPath, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        await PlanInitLock.WaitAsync(ct);
        try
        {
            if (!forceRediscovery &&
                _currentPlan != null &&
                _currentPlanLazyMode == Config.Current.Hardware.BenchmarkLazyMode &&
                _currentPlanOffloadCap == Config.Current.Hardware.BenchmarkMaxOffloadLayers &&
                _currentPlanLoadIdentity == PlanLoadIdentity &&
                string.Equals(_currentPlanQuantizationKey, normalizedQuantizationKey, StringComparison.OrdinalIgnoreCase) &&
                string.Equals(_currentPlan.PlanModelPath, normalizedPath, StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            var cacheKey = BuildExecutionPlanCacheKey(normalizedPath, discoveryTokenTarget, normalizedQuantizationKey);

            BenchmarkExecutionPlan? plan = null;
            if (!forceRediscovery)
            {
                plan = await TryLoadCachedExecutionPlanAsync(
                    key: cacheKey,
                    nativeModelPath: normalizedNativePath,
                    nativeQuantizationKey: normalizedNativeQuantizationKey,
                    ct: ct);
                if (plan != null)
                    AnsiConsole.MarkupLine("[green]Loaded benchmark execution plan from SQLite cache.[/]");
            }

            if (plan == null)
            {
                plan = await BuildDynamicExecutionPlanAsync(
                    q8ModelPath: normalizedPath,
                    nativeModelPath: normalizedNativePath,
                    q8QuantizationKey: normalizedQuantizationKey,
                    nativeQuantizationKey: normalizedNativeQuantizationKey,
                    discoveryTokenTarget: discoveryTokenTarget,
                    ct: ct);
                await UpsertCachedExecutionPlanAsync(cacheKey, plan, ct);
            }

            lock (SlotSync)
            {
                _currentPlan = plan;
                _currentPlanLazyMode = Config.Current.Hardware.BenchmarkLazyMode;
                _currentPlanOffloadCap = Config.Current.Hardware.BenchmarkMaxOffloadLayers;
                _currentPlanLoadIdentity = PlanLoadIdentity;
                _currentPlanQuantizationKey = normalizedQuantizationKey;
                _resourceScheduler = new GpuResourceScheduler();
            }

            AnsiConsole.Write(new Rule("[yellow]Benchmark Execution Plan[/]") { Justification = Justify.Left });
            AnsiConsole.MarkupLine($"[green]Static ngl:[/] [cyan]{plan.StaticNgl}[/]");
            AnsiConsole.MarkupLine($"[green]{Markup.Escape(normalizedQuantizationKey)} probe:[/] [cyan]{(plan.Q8ModelSizeBytes / 1024d / 1024d / 1024d):F2} GB @ ngl={plan.Q8StableNgl}[/]");
            AnsiConsole.MarkupLine($"[green]Native anchor:[/] [cyan]{(plan.NativeModelSizeBytes / 1024d / 1024d / 1024d):F2} GB @ ngl={plan.NativeStableNgl}[/]");
            AnsiConsole.MarkupLine($"[green]Uses GPU:[/] [cyan]{plan.UsesGpu}[/]");
            AnsiConsole.MarkupLine($"[green]GPU group size:[/] [cyan]{plan.GroupSize}[/]");
            AnsiConsole.MarkupLine($"[green]Max parallel benchmark slots:[/] [cyan]{CurrentParallelSlotCount}[/]");
            if (plan.IndependentMaxModelSizeBytes > 0)
            {
                AnsiConsole.MarkupLine(
                    $"[green]Independent-worker crossover:[/] [cyan]{plan.IndependentMaxModelSizeBytes / 1024d / 1024d / 1024d:F2} GB[/]");
            }
            AnsiConsole.MarkupLine($"[green]Quantization key:[/] [cyan]{Markup.Escape(normalizedQuantizationKey)}[/]");
            if (Cache.GpuMemoryLimitsGb.Count == 0)
            {
                AnsiConsole.MarkupLine("[green]GPU memory limits:[/] [grey]none[/]");
            }
            else
            {
                string limits = string.Join(", ", Cache.GpuMemoryLimitsGb.OrderBy(x => x.Key).Select(x => $"GPU {x.Key}={x.Value:0.###} GB"));
                AnsiConsole.MarkupLine($"[green]GPU memory limits:[/] [cyan]{Markup.Escape(limits)}[/]");
            }

            foreach (var slot in plan.SharedProfile.Slots.Concat(plan.IndependentProfile.Slots))
            {
                AnsiConsole.MarkupLine(
                    $"  [grey]Slot {slot.SlotId}:[/] {Markup.Escape(slot.DisplayName)} @ probe ngl={slot.Q8StableNgl}");
                string tensorSplit = BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli);
                if (!string.IsNullOrWhiteSpace(tensorSplit))
                {
                    AnsiConsole.MarkupLine($"    [grey]tensor split:[/] {Markup.Escape(tensorSplit.Trim())}");
                }
            }
        }
        finally
        {
            PlanInitLock.Release();
        }
    }

    public async Task<bool> TryInitializeExecutionPlanFromCacheAsync(
        int discoveryTokenTarget = 8192,
        string quantizationKey = "Q8_0",
        string? nativeModelPath = null,
        string nativeQuantizationKey = "BF16",
        string? preferredPlanModelPath = null,
        CancellationToken ct = default)
        => await TryInitializeDynamicExecutionPlanFromCacheAsync(
            discoveryTokenTarget: discoveryTokenTarget,
            q8QuantizationKey: quantizationKey,
            nativeModelPath: nativeModelPath,
            nativeQuantizationKey: nativeQuantizationKey,
            preferredPlanModelPath: preferredPlanModelPath,
            ct: ct);

    public async Task<bool> TryInitializeDynamicExecutionPlanFromCacheAsync(
        int discoveryTokenTarget = 8192,
        string q8QuantizationKey = "Q8_0",
        string? nativeModelPath = null,
        string nativeQuantizationKey = "BF16",
        string? preferredPlanModelPath = null,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(q8QuantizationKey))
            throw new ArgumentException("Quantization key was null or empty.", nameof(q8QuantizationKey));

        string normalizedQuantizationKey = q8QuantizationKey.Trim().ToUpperInvariant();
        string planModelPath = string.IsNullOrWhiteSpace(preferredPlanModelPath)
            ? $"cached://{normalizedQuantizationKey}"
            : Path.GetFullPath(preferredPlanModelPath);

        var cacheKey = BuildExecutionPlanCacheKey(planModelPath, discoveryTokenTarget, normalizedQuantizationKey);
        AnsiConsole.MarkupLine(
            $"[grey]Checking execution-plan cache:[/] quant={Markup.Escape(normalizedQuantizationKey)}, tokens={discoveryTokenTarget}");

        var plan = await TryLoadCachedExecutionPlanAsync(
            key: cacheKey,
            nativeModelPath: nativeModelPath,
            nativeQuantizationKey: nativeQuantizationKey,
            ct: ct);
        if (plan == null)
        {
            AnsiConsole.MarkupLine($"[yellow]Execution-plan cache miss:[/] full {Markup.Escape(normalizedQuantizationKey)} probe will run.");
            return false;
        }

        lock (SlotSync)
        {
            _currentPlan = plan;
            _currentPlanLazyMode = Config.Current.Hardware.BenchmarkLazyMode;
            _currentPlanOffloadCap = Config.Current.Hardware.BenchmarkMaxOffloadLayers;
            _currentPlanLoadIdentity = PlanLoadIdentity;
            _currentPlanQuantizationKey = normalizedQuantizationKey;
            _resourceScheduler = new GpuResourceScheduler();
        }

        AnsiConsole.MarkupLine("[green]Loaded benchmark execution plan from SQLite cache (probe rebuild skipped).[/]");
        return true;
    }

    public async Task ClampStaticNglWithBaseModelAsync(
        string baseModelPath,
        int discoveryTokenTarget = 8192,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(baseModelPath))
            throw new ArgumentException("Base model path was null or empty.", nameof(baseModelPath));

        if (_currentPlan == null)
            throw new InvalidOperationException(
                "Benchmark execution plan has not been initialized. Call EnsureExecutionPlanAsync() first.");

        if (!_currentPlan.UsesGpu)
            return;

        await PlanInitLock.WaitAsync(ct);
        try
        {
            if (_currentPlan == null || !_currentPlan.UsesGpu)
                return;

            var slot = _currentPlan.Slots[0];

            string probeRoot = Path.Combine(Cache.ModelMagicQuantDirectory!, "_benchmark_plan_probe_base");
            Directory.CreateDirectory(probeRoot);

            string probeCorpusDir = Path.Combine(probeRoot, "_ppl_corpora");
            Directory.CreateDirectory(probeCorpusDir);

            string corpusPath = Path.Combine(probeCorpusDir, "ppl_corpus_general.txt");
            await PreparePplCorpusAsync("general", corpusPath, discoveryTokenTarget);

            int startingNgl = _currentPlan.StaticNgl;
            int? chosen = null;

            AnsiConsole.Write(new Rule("[yellow]Clamping Static ngl With Base Model[/]")
            { Justification = Justify.Left });
            AnsiConsole.MarkupLine($"[grey]Base model:[/] {Markup.Escape(baseModelPath)}");
            AnsiConsole.MarkupLine($"[grey]Starting from Q8-discovered ngl:[/] [cyan]{startingNgl}[/]");

            foreach (int ngl in BuildNglFallbackList(startingNgl).Where(n => n > 0))
            {
                ct.ThrowIfCancellationRequested();

                AnsiConsole.MarkupLine($"[grey]Base clamp probe:[/] [cyan]ngl={ngl}[/]");

                bool benchOk = await ProbeLlamaBenchAtFixedNglAsync(baseModelPath, slot, ngl, probeRoot);
                if (!benchOk)
                {
                    AnsiConsole.MarkupLine($"[grey]  llama-bench failed at ngl={ngl}[/]");
                    continue;
                }

                bool pplOk = await ProbePerplexityAtFixedNglAsync(baseModelPath, slot, ngl, corpusPath, probeRoot);
                if (!pplOk)
                {
                    AnsiConsole.MarkupLine($"[grey]  perplexity failed at ngl={ngl}[/]");
                    continue;
                }

                chosen = ngl;
                break;
            }

            if (!chosen.HasValue)
            {
                AnsiConsole.MarkupLine(
                    "[yellow]Base model could not sustain the discovered GPU ngl. Falling back to a CPU benchmark plan.[/]");

                var cpuPlan = BenchmarkExecutionPlan.CreateCpuPlan(_currentPlan.PlanModelPath) with
                {
                    ProbeSchemaVersion = _currentPlan.ProbeSchemaVersion,
                    Q8ModelSizeBytes = _currentPlan.Q8ModelSizeBytes,
                    Q8StableNgl = 0,
                    NativeModelSizeBytes = _currentPlan.NativeModelSizeBytes,
                    NativeStableNgl = 0,
                    NativeQuantizationKey = _currentPlan.NativeQuantizationKey,
                    MaxCandidateNgl = _currentPlan.MaxCandidateNgl,
                    GpuMemoryLimitsJson = _currentPlan.GpuMemoryLimitsJson,
                    TensorSplitJson = "{}"
                };

                lock (SlotSync)
                {
                    _currentPlan = cpuPlan;
                    _resourceScheduler = new GpuResourceScheduler();
                }

                var cacheKeyCpu = BuildExecutionPlanCacheKey(
                    _currentPlan.PlanModelPath,
                    discoveryTokenTarget,
                    _currentPlanQuantizationKey);
                await UpsertCachedExecutionPlanAsync(cacheKeyCpu, _currentPlan, ct);

                return;
            }

            if (chosen.Value != _currentPlan.StaticNgl)
            {
                var updated = _currentPlan with { StaticNgl = chosen.Value };

                lock (SlotSync)
                {
                    _currentPlan = updated;
                    _resourceScheduler = new GpuResourceScheduler();
                }
            }

            var cacheKey = BuildExecutionPlanCacheKey(
                _currentPlan.PlanModelPath,
                discoveryTokenTarget,
                _currentPlanQuantizationKey);
            await UpsertCachedExecutionPlanAsync(cacheKey, _currentPlan, ct);

            AnsiConsole.MarkupLine($"[green]Base-model clamped static ngl:[/] [cyan]{chosen.Value}[/]");
        }
        finally
        {
            PlanInitLock.Release();
        }
    }

    private async Task<BenchmarkExecutionPlan> BuildDynamicExecutionPlanAsync(
        string q8ModelPath,
        string nativeModelPath,
        string q8QuantizationKey,
        string nativeQuantizationKey,
        int discoveryTokenTarget,
        CancellationToken ct)
    {
        var plan = await BuildExecutionPlanAsync(q8ModelPath, discoveryTokenTarget, ct);
        return await MeasureNativeExecutionPlanAsync(plan, nativeModelPath, nativeQuantizationKey,
            discoveryTokenTarget, ct);
    }

    private async Task<BenchmarkExecutionPlan> MeasureNativeExecutionPlanAsync(
        BenchmarkExecutionPlan plan, string nativeModelPath, string nativeQuantizationKey,
        int discoveryTokenTarget, CancellationToken ct)
    {
        string q8ModelPath = plan.PlanModelPath;
        if (!plan.UsesGpu)
        {
            return plan with
            {
                ProbeSchemaVersion = DynamicProbeSchemaVersion,
                Q8ModelSizeBytes = TryGetModelSize(q8ModelPath),
                Q8StableNgl = 0,
                NativeModelSizeBytes = TryGetModelSize(nativeModelPath),
                NativeStableNgl = 0,
                NativeQuantizationKey = nativeQuantizationKey,
                MaxCandidateNgl = plan.MaxCandidateNgl,
                GpuMemoryLimitsJson = SerializeGpuMemoryLimits(),
                TensorSplitJson = SerializeTensorSplitMap(plan.Slots)
            };
        }

        string nativeProbeRoot = Path.Combine(Cache.ModelMagicQuantDirectory!, "_benchmark_plan_probe_native");
        Directory.CreateDirectory(nativeProbeRoot);
        string nativeCorpusDir = Path.Combine(nativeProbeRoot, "_ppl_corpora");
        Directory.CreateDirectory(nativeCorpusDir);
        string nativeCorpusPath = Path.Combine(nativeCorpusDir, "ppl_corpus_general.txt");
        await PreparePplCorpusAsync("general", nativeCorpusPath, discoveryTokenTarget);

        BenchmarkSlot? nativeProbeSlot = await ProbeSlotCapacityAsync(
            nativeModelPath,
            plan.Slots[0] with { ProbeSamples = [] },
            plan.MaxCandidateNgl,
            nativeCorpusPath,
            nativeProbeRoot,
            ct);
        int? nativeStableNgl = nativeProbeSlot?.Q8StableNgl;

        if (!nativeStableNgl.HasValue || nativeStableNgl.Value <= 0)
        {
            AnsiConsole.MarkupLine(
                "[yellow]Native anchor unavailable; keeping Q8 GPU plan and using conservative Q8-only dynamic NGL fallback.[/]");
            return plan with
            {
                ProbeSchemaVersion = DynamicProbeSchemaVersion,
                Q8ModelSizeBytes = TryGetModelSize(q8ModelPath),
                Q8StableNgl = plan.StaticNgl,
                NativeModelSizeBytes = TryGetModelSize(nativeModelPath),
                NativeStableNgl = 0,
                NativeQuantizationKey = nativeQuantizationKey,
                MaxCandidateNgl = plan.MaxCandidateNgl,
                GpuMemoryLimitsJson = SerializeGpuMemoryLimits(),
                TensorSplitJson = SerializeTensorSplitMap(plan.Slots)
            };
        }

        return plan with
        {
            ProbeSchemaVersion = DynamicProbeSchemaVersion,
            Q8ModelSizeBytes = TryGetModelSize(q8ModelPath),
            Q8StableNgl = plan.StaticNgl,
            NativeModelSizeBytes = TryGetModelSize(nativeModelPath),
            NativeStableNgl = nativeStableNgl.Value,
            NativeQuantizationKey = nativeQuantizationKey,
            MaxCandidateNgl = plan.MaxCandidateNgl,
            GpuMemoryLimitsJson = SerializeGpuMemoryLimits(),
            TensorSplitJson = SerializeTensorSplitMap(plan.Slots)
        };
    }

    // Used by the bounded qualification harness to release the worker between anchors.
    internal async Task<string> MeasureCarrierPlanCheckpointAsync(
        string path, string quantizationKey, int tokenTarget, string inputIdentity, CancellationToken ct)
    {
        var key = BuildExecutionPlanCacheKey(path, tokenTarget, quantizationKey);
        var plan = await BuildExecutionPlanAsync(path, tokenTarget, ct);
        if (!plan.UsesGpu || plan.StaticNgl <= 0)
            throw new InvalidOperationException("Carrier GPU qualification did not finish successfully.");
        return JsonSerializer.Serialize(new CarrierPlanCheckpoint(key, inputIdentity, plan));
    }

    internal async Task CompleteExecutionPlanCheckpointAsync(
        string payload, string path, string quantizationKey, string nativePath,
        string nativeQuantizationKey, int tokenTarget, string inputIdentity,
        Func<Task> verifyLiveInputs, CancellationToken ct)
    {
        var key = BuildExecutionPlanCacheKey(path, tokenTarget, quantizationKey);
        var checkpoint = JsonSerializer.Deserialize<CarrierPlanCheckpoint>(payload);
        if (checkpoint == null || checkpoint.Key != key || checkpoint.InputIdentity != inputIdentity ||
            checkpoint.Plan.PlanModelPath != path || !checkpoint.Plan.UsesGpu ||
            checkpoint.Plan.StaticNgl <= 0)
            throw new InvalidDataException("Carrier plan checkpoint does not match the live probe inputs.");

        var plan = await MeasureNativeExecutionPlanAsync(checkpoint.Plan, nativePath, nativeQuantizationKey,
            tokenTarget, ct);
        if (plan.NativeStableNgl <= 0)
            throw new InvalidOperationException("Native GPU qualification did not finish successfully.");
        await verifyLiveInputs();
        await UpsertCachedExecutionPlanAsync(key, plan, ct);
    }

    private sealed record CarrierPlanCheckpoint(
        ExecutionPlanCacheKey Key, string InputIdentity, BenchmarkExecutionPlan Plan);

    private async Task<BenchmarkExecutionPlan> BuildExecutionPlanAsync(
        string q8ModelPath,
        int discoveryTokenTarget,
        CancellationToken ct)
    {
        int gpuCount = Cache.SysInfo?.GpuInfo?
            .Count(x => x.GpuVendor != GpuVendor.Cpu && x.GpuVendor != GpuVendor.Unknown) ?? 0;
        int[] allGpuIndices = Config.Current.Hardware.BenchmarkGpuIndex is int selectedIndex
            ? [selectedIndex]
            : SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(Config.Current.Hardware) != null
                ? [0]
                : Enumerable.Range(0, gpuCount).ToArray();

        if (allGpuIndices.Length == 0)
        {
            return BenchmarkExecutionPlan.CreateCpuPlan(q8ModelPath);
        }

        string probeRoot = Path.Combine(Cache.ModelMagicQuantDirectory!, "_benchmark_plan_probe");
        Directory.CreateDirectory(probeRoot);

        var metadata = await _ggufMetadataReader.ReadAsync(q8ModelPath, probeRoot, ct);
        int maxOffloadNgl = metadata.BlockCount is > 0
            ? checked(metadata.BlockCount.Value + 1)
            : throw new InvalidOperationException(
                "Q8 GGUF metadata did not expose a positive architecture block_count; " +
                "an exact full-offload ceiling cannot be planned safely.");
        maxOffloadNgl = ApplyOffloadCap(maxOffloadNgl, Config.Current.Hardware.BenchmarkMaxOffloadLayers);

        string probeCorpusDir = Path.Combine(probeRoot, "_ppl_corpora");
        Directory.CreateDirectory(probeCorpusDir);
        string corpusPath = Path.Combine(probeCorpusDir, "ppl_corpus_general.txt");
        await PreparePplCorpusAsync("general", corpusPath, discoveryTokenTarget);

        var sharedSeed = new BenchmarkSlot(0, "shared", allGpuIndices, 0, []);
        _ = BuildTensorSplitArgs(sharedSeed, LlamaGpuTool.CommonCli);

        BenchmarkSlot? sharedSlot = await ProbeSlotCapacityAsync(
            q8ModelPath,
            sharedSeed,
            maxOffloadNgl,
            corpusPath,
            probeRoot,
            ct);

        if (sharedSlot == null || sharedSlot.Q8StableNgl <= 0)
        {
            AnsiConsole.MarkupLine(
                "[yellow]Q8 discovery could not establish a stable GPU ngl. Falling back to a single CPU slot.[/]");
            return BenchmarkExecutionPlan.CreateCpuPlan(q8ModelPath);
        }

        var independentSlots = new List<BenchmarkSlot>();
        if (allGpuIndices.Length > 1)
        {
            foreach (int gpuIndex in allGpuIndices)
            {
                var seed = new BenchmarkSlot(gpuIndex, "independent", [gpuIndex], 0, []);
                BenchmarkSlot? discovered = await ProbeSlotCapacityAsync(
                    q8ModelPath,
                    seed,
                    maxOffloadNgl,
                    corpusPath,
                    probeRoot,
                    ct);

                if (discovered == null || discovered.Q8StableNgl <= 0)
                {
                    AnsiConsole.MarkupLine(
                        $"[yellow]Independent slot GPU[{gpuIndex}] was not stable; independent topology disabled.[/]");
                    independentSlots.Clear();
                    break;
                }

                independentSlots.Add(discovered);
            }
        }

        BenchmarkTopologyProfile sharedProfile = await MeasureTopologyProfileAsync(
            "shared", q8ModelPath, [sharedSlot], corpusPath, probeRoot, ct);

        if (sharedProfile.Slots.Count == 0)
        {
            AnsiConsole.MarkupLine(
                "[yellow]Shared GPU topology failed its concurrent throughput validation. Falling back to CPU.[/]");
            return BenchmarkExecutionPlan.CreateCpuPlan(q8ModelPath);
        }

        BenchmarkTopologyProfile independentProfile = independentSlots.Count > 1
            ? await MeasureTopologyProfileAsync(
                "independent", q8ModelPath, independentSlots, corpusPath, probeRoot, ct)
            : new BenchmarkTopologyProfile("independent", [], 0, 0);

        ulong q8Size = TryGetModelSize(q8ModelPath);
        ulong independentMaxModelSizeBytes = independentProfile.Slots.Count > 1
            ? BenchmarkGpuPlanner.EstimateIndependentCrossoverBytes(
                q8Size,
                maxOffloadNgl,
                sharedProfile.MeasuredSecondsPerPass,
                independentProfile.Slots)
            : 0;

        if (independentMaxModelSizeBytes > 0)
        {
            AnsiConsole.MarkupLine(
                $"[green]Measured topology crossover:[/] models up to " +
                $"[cyan]{independentMaxModelSizeBytes / 1024d / 1024d / 1024d:F2} GB[/] use independent GPU workers; larger models use shared GPUs.");
        }

        return new BenchmarkExecutionPlan(
            PlanModelPath: q8ModelPath,
            StaticNgl: sharedSlot.Q8StableNgl,
            UsesGpu: true,
            GroupSize: allGpuIndices.Length,
            Slots: sharedProfile.Slots,
            MaxCandidateNgl: maxOffloadNgl,
            IndependentSlots: independentProfile.Slots,
            IndependentMaxModelSizeBytes: independentMaxModelSizeBytes,
            SharedMeasuredJobsPerSecond: sharedProfile.MeasuredJobsPerSecond,
            SharedMeasuredSecondsPerPass: sharedProfile.MeasuredSecondsPerPass,
            IndependentMeasuredJobsPerSecond: independentProfile.MeasuredJobsPerSecond,
            IndependentMeasuredSecondsPerPass: independentProfile.MeasuredSecondsPerPass);
    }

    private async Task<BenchmarkSlot?> ProbeSlotCapacityAsync(
        string modelPath,
        BenchmarkSlot seed,
        int maxOffloadNgl,
        string corpusPath,
        string probeRoot,
        CancellationToken ct)
    {
        var samples = new List<GpuProbeSample>();

        async Task<GpuProbeSample> Probe(int ngl)
        {
            var sample = await ProbePerplexitySampleAsync(
                modelPath, seed, ngl, corpusPath, probeRoot, "capacity", ct);
            samples.Add(sample);
            return sample;
        }

        AnsiConsole.MarkupLine(
            $"[grey]Capacity probe:[/] {Markup.Escape(seed.DisplayName)} probe ceiling ngl={maxOffloadNgl}");

        var full = await Probe(maxOffloadNgl);
        int stableNgl;

        if (full.Success)
        {
            stableNgl = maxOffloadNgl;
            int lowerNgl = Math.Max(1, (int)Math.Floor(maxOffloadNgl * 0.72d));
            if (lowerNgl < stableNgl)
                await Probe(lowerNgl);
        }
        else
        {
            int low = 0;
            int high = maxOffloadNgl - 1;

            while (low < high)
            {
                ct.ThrowIfCancellationRequested();
                int candidate = low + ((high - low + 1) / 2);
                var sample = await Probe(candidate);
                if (sample.Success)
                    low = candidate;
                else
                    high = candidate - 1;
            }

            stableNgl = low;
        }

        if (stableNgl <= 0)
            return null;

        int successfulDistinct = samples.Where(x => x.Success).Select(x => x.Ngl).Distinct().Count();
        if (successfulDistinct < 2)
        {
            int lowerNgl = Math.Max(1, (int)Math.Floor(stableNgl * 0.72d));
            if (lowerNgl < stableNgl)
                await Probe(lowerNgl);
        }

        AnsiConsole.MarkupLine(
            $"[green]Stable capacity:[/] {Markup.Escape(seed.DisplayName)} ngl={stableNgl}/{maxOffloadNgl}");

        return seed with
        {
            Q8StableNgl = stableNgl,
            ProbeSamples = samples
        };
    }

    private async Task<BenchmarkTopologyProfile> MeasureTopologyProfileAsync(
        string profileName,
        string modelPath,
        IReadOnlyList<BenchmarkSlot> slots,
        string corpusPath,
        string probeRoot,
        CancellationToken ct)
    {
        var stopwatch = Stopwatch.StartNew();
        var tasks = slots.Select(slot => ProbePerplexitySampleAsync(
            modelPath,
            slot,
            slot.Q8StableNgl,
            corpusPath,
            probeRoot,
            $"throughput_{profileName}",
            ct));

        GpuProbeSample[] samples = await Task.WhenAll(tasks);
        stopwatch.Stop();

        if (samples.Any(x => !x.Success))
        {
            AnsiConsole.MarkupLine(
                $"[yellow]Topology throughput validation failed for {Markup.Escape(profileName)}.[/]");
            return new BenchmarkTopologyProfile(profileName, [], 0, 0);
        }

        double jobsPerSecond = slots.Count / Math.Max(0.001d, stopwatch.Elapsed.TotalSeconds);
        double secondsPerPass = samples.Average(x => x.SecondsPerPass);
        AnsiConsole.MarkupLine(
            $"[green]Topology throughput:[/] {Markup.Escape(profileName)} = " +
            $"[cyan]{jobsPerSecond:F4} jobs/s[/], {secondsPerPass:F2} s/pass");

        return new BenchmarkTopologyProfile(
            profileName,
            slots,
            jobsPerSecond,
            secondsPerPass);
    }

    private async Task<GpuProbeSample> ProbePerplexitySampleAsync(
        string modelPath,
        BenchmarkSlot slot,
        int fixedNgl,
        string corpusPath,
        string probeRoot,
        string phase,
        CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();

        if (slot.UsesGpu)
            EnsureOffloadRequestWithinCap(fixedNgl, Config.Current.Hardware.BenchmarkMaxOffloadLayers);

        string devices = slot.DeviceIndices.Length == 0
            ? "cpu"
            : string.Join("-", slot.DeviceIndices);
        string logFile = Path.Combine(
            probeRoot,
            $"probe_ppl_{phase}_{slot.ProfileName}_gpu{devices}_ngl{fixedNgl}.log");

        bool confirmOffload = slot.UsesGpu && fixedNgl > 0 &&
            (Config.Current.Hardware.BenchmarkMaxOffloadLayers != null || UsesMeasuredComponentOffloadLimit());
        var cmd = BenchmarkCommands.Perplexity(_bins.Ppl, modelPath, corpusPath, slot.UsesGpu,
            fixedNgl, BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli),
            lazyMode: Config.Current.Hardware.BenchmarkLazyMode,
            reportPlacement: confirmOffload || Config.Current.Hardware.RequireLazyComponentPlacement);

        var stopwatch = Stopwatch.StartNew();
        var result = await RunNativeCommandAsync(cmd, logFile, slot.BuildProcessEnv());
        stopwatch.Stop();

        if (!result.Success)
            return new GpuProbeSample(fixedNgl, false, 0, stopwatch.Elapsed.TotalSeconds);

        if ((confirmOffload && BenchmarkLogParser.ReadActualOffloadLayers(File.ReadLines(logFile)) != fixedNgl) ||
            (Config.Current.Hardware.RequireLazyComponentPlacement && !ConfirmsLazyComponentPlacement(logFile)))
            return new GpuProbeSample(fixedNgl, false, 0, stopwatch.Elapsed.TotalSeconds);

        try
        {
            var parsed = BenchmarkLogParser.ParsePerplexity(logFile, allowMissingKld: true);
            string clean = BenchmarkLogParser.StripAnsi(result.LogOutput);
            var passMatch = Regex.Match(
                clean,
                @"([0-9]+(?:\.[0-9]+)?)\s+seconds per pass",
                RegexOptions.IgnoreCase);
            double secondsPerPass = passMatch.Success
                ? double.Parse(passMatch.Groups[1].Value, CultureInfo.InvariantCulture)
                : stopwatch.Elapsed.TotalSeconds;

            return new GpuProbeSample(
                fixedNgl,
                parsed.Ppl > 0,
                secondsPerPass,
                stopwatch.Elapsed.TotalSeconds);
        }
        catch
        {
            return new GpuProbeSample(fixedNgl, false, 0, stopwatch.Elapsed.TotalSeconds);
        }
    }

    internal static string? ReferencePolicyHint => _currentPlan?.ReferencePolicy;
    internal static double? PinnedPlanRam => _currentPlan?.RecordedRam;

    internal static double? CompatiblePlanRam(string saved, string live)
    {
        // MemTotal includes boot-dependent kernel reservations. Only an explicit opt-in or pinned replay
        // can reuse a route across this difference. Keep every other field exact.
        var a = saved.Split('|');
        var b = live.Split('|');
        if (a.Length < 4 || a.Length != b.Length || !a[1].StartsWith("ram:", StringComparison.Ordinal) ||
            !b[1].StartsWith("ram:", StringComparison.Ordinal) ||
            !double.TryParse(a[1].AsSpan(4), NumberStyles.AllowDecimalPoint, CultureInfo.CurrentCulture, out double prior) ||
            !double.TryParse(b[1].AsSpan(4), NumberStyles.AllowDecimalPoint, CultureInfo.CurrentCulture, out double current) ||
            prior <= 0 || current <= 0 || Math.Abs(prior - current) > Math.Min(1, current * .01)) return null;
        a[1] = b[1];
        return a.SequenceEqual(b) ? prior : null;
    }

    private async Task<BenchmarkExecutionPlan?> TryLoadCachedExecutionPlanAsync(
        ExecutionPlanCacheKey key,
        string? nativeModelPath,
        string nativeQuantizationKey,
        CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var aiModelHashId = await GetOrCreateAiModelHashIdAsync(db, ct);
        var imatrixDefinitionId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, aiModelHashId, createIfMissing: false, ct);
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();

        // Hardware execution-plan probes are intentionally NOT invalidated by tensor grouping
        // profile changes. Regex/profile edits change benchmark/learned-truth semantics, but the
        // Q8/native hardware capability plan is still valid for the same architecture family,
        // exact model hash, imatrix identity, quantized artifact fingerprint, hardware, and token
        // target. Prefer a current-profile row when present, then fall back to the newest
        // compatible row from any prior TensorGroupProfile.
        bool pinned = OperatingSystem.IsLinux() && (Config.Current.Discovery.ResumeMeasuredFrontierSha256 != null ||
            Config.Current.Discovery.ReuseCompatibleGpuPlan);
        var compatibleRows = await db.ExecutionPlanProbeCaches
            .AsNoTracking()
            .Where(x =>
                x.ArchitectureFamilyId == architectureFamilyId &&
                x.AiModelHashId == aiModelHashId &&
                x.ImatrixDefinitionId == imatrixDefinitionId &&
                (pinned || x.HardwareFingerprint == key.HardwareFingerprint) &&
                x.QuantizedModelFingerprint == key.QuantizedModelFingerprint &&
                x.QuantizationKey == key.QuantizationKey &&
                x.DiscoveryTokenTarget == key.DiscoveryTokenTarget)
            .OrderByDescending(x => x.TensorGroupProfileId == tensorGroupProfileId)
            .ThenByDescending(x => x.UpdatedUtc)
            .ThenByDescending(x => x.CreatedUtc)
            .ToListAsync(ct);

        var row = compatibleRows.FirstOrDefault(x => x.HardwareFingerprint == key.HardwareFingerprint);
        if (row == null && pinned)
            row = compatibleRows.FirstOrDefault(x => x.UsesGpu &&
                CompatiblePlanRam(x.HardwareFingerprint, key.HardwareFingerprint) != null);

        if (row == null)
            return null;

        if (row.TensorGroupProfileId != tensorGroupProfileId)
        {
            AnsiConsole.MarkupLine(
                $"[grey]Execution-plan cache reused from prior tensor profile {row.TensorGroupProfileId}; hardware probe cache is profile-compatible.[/]");
        }

        if (row.ProbeSchemaVersion < DynamicProbeSchemaVersion)
        {
            AnsiConsole.MarkupLine("[yellow]Execution-plan cache row uses old probe schema; re-probing.[/]");
            return null;
        }

        if (row.GpuMemoryLimitsJson != SerializeGpuMemoryLimits())
        {
            AnsiConsole.MarkupLine("[yellow]Execution-plan cache row GPU memory limits differ from current config; re-probing.[/]");
            return null;
        }

        string normalizedNativeQuantizationKey = (nativeQuantizationKey ?? string.Empty).Trim().ToUpperInvariant();
        if (!string.Equals((row.NativeQuantizationKey ?? string.Empty).Trim().ToUpperInvariant(), normalizedNativeQuantizationKey, StringComparison.Ordinal))
        {
            AnsiConsole.MarkupLine("[yellow]Execution-plan cache native quantization key changed; re-probing.[/]");
            return null;
        }

        if (!string.IsNullOrWhiteSpace(nativeModelPath))
        {
            ulong nativeSize = TryGetModelSize(Path.GetFullPath(nativeModelPath));
            if (nativeSize > 0 && row.NativeModelSizeBytes != nativeSize)
            {
                AnsiConsole.MarkupLine("[yellow]Execution-plan cache native model size changed; re-probing.[/]");
                return null;
            }
        }

        if (!row.UsesGpu)
        {
            return BenchmarkExecutionPlan.CreateCpuPlan(key.PlanModelPath) with
            {
                ProbeSchemaVersion = row.ProbeSchemaVersion,
                Q8ModelSizeBytes = row.Q8ModelSizeBytes,
                NativeModelSizeBytes = row.NativeModelSizeBytes,
                NativeQuantizationKey = row.NativeQuantizationKey ?? string.Empty,
                GpuMemoryLimitsJson = row.GpuMemoryLimitsJson ?? "{}"
            };
        }

        if (!BenchmarkTopologyCacheCodec.TryDeserialize(
                row.SlotsJson,
                out int maxOffloadNgl,
                out ulong independentMaxModelSizeBytes,
                out var sharedProfile,
                out var independentProfile) ||
            sharedProfile == null ||
            independentProfile == null)
        {
            AnsiConsole.MarkupLine("[yellow]Execution-plan cache topology JSON was unreadable. Re-probing.[/]");
            return null;
        }

        if (Config.Current.Hardware.BenchmarkMaxOffloadLayers is int cap &&
            (new[] { maxOffloadNgl, row.StaticNgl, row.Q8StableNgl, row.NativeStableNgl }.Any(layers => layers > cap) ||
             sharedProfile.Slots.Concat(independentProfile.Slots).Any(slot => slot.Q8StableNgl > cap)))
        {
            AnsiConsole.MarkupLine("[yellow]Execution-plan cache exceeds the configured offload ceiling.[/]");
            return null;
        }

        foreach (var slot in sharedProfile.Slots.Concat(independentProfile.Slots))
        {
            _ = BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli);
        }

        // NativeStableNgl == 0 is valid and represents "native anchor unavailable"
        // while still running a Q8-based GPU plan.
        if (row.UsesGpu &&
            (row.Q8ModelSizeBytes == 0 || row.NativeModelSizeBytes == 0 || row.Q8StableNgl <= 0))
        {
            AnsiConsole.MarkupLine("[yellow]Execution-plan cache row is missing dynamic anchor metadata; re-probing.[/]");
            return null;
        }

        // A fresh discovery also needs to resolve the same reference definition
        // as its cached measurements. This hint must be reconstructed from live inputs.
        string? referencePolicy = null;
        if (pinned && Config.Current.Discovery.ReuseCompatibleGpuPlan && row.UsesGpu)
        {
            string path = Path.Combine(new ModelArtifactPathService().BenchDir,
                (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString(), "bench_metrics.json");
            if (File.Exists(path))
            {
                try { referencePolicy = JsonSerializer.Deserialize<BenchmarkResult>(await File.ReadAllTextAsync(path, ct))?.Evidence?.ExecutionPolicyHash; }
                catch (JsonException) { /* Invalid evidence supplies no hint. */ }
            }
        }
        return new BenchmarkExecutionPlan(
            PlanModelPath: key.PlanModelPath,
            ReferencePolicy: referencePolicy,
            RecordedRam: pinned ? CompatiblePlanRam(row.HardwareFingerprint, key.HardwareFingerprint) : null,
            StaticNgl: row.StaticNgl,
            UsesGpu: row.UsesGpu,
            GroupSize: row.GroupSize,
            Slots: sharedProfile.Slots,
            ProbeSchemaVersion: row.ProbeSchemaVersion,
            Q8ModelSizeBytes: row.Q8ModelSizeBytes,
            Q8StableNgl: row.Q8StableNgl,
            NativeModelSizeBytes: row.NativeModelSizeBytes,
            NativeStableNgl: row.NativeStableNgl,
            NativeQuantizationKey: row.NativeQuantizationKey ?? string.Empty,
            MaxCandidateNgl: maxOffloadNgl,
            GpuMemoryLimitsJson: row.GpuMemoryLimitsJson ?? "{}",
            TensorSplitJson: row.TensorSplitJson ?? "{}",
            IndependentSlots: independentProfile.Slots,
            IndependentMaxModelSizeBytes: independentMaxModelSizeBytes,
            SharedMeasuredJobsPerSecond: sharedProfile.MeasuredJobsPerSecond,
            SharedMeasuredSecondsPerPass: sharedProfile.MeasuredSecondsPerPass,
            IndependentMeasuredJobsPerSecond: independentProfile.MeasuredJobsPerSecond,
            IndependentMeasuredSecondsPerPass: independentProfile.MeasuredSecondsPerPass);
    }

    private async Task UpsertCachedExecutionPlanAsync(
        ExecutionPlanCacheKey key,
        BenchmarkExecutionPlan plan,
        CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var aiModelHashId = await GetOrCreateAiModelHashIdAsync(db, ct);
        var imatrixDefinitionId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, aiModelHashId, createIfMissing: true, ct);
        int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();

        var existing = await db.ExecutionPlanProbeCaches
            .FirstOrDefaultAsync(x =>
                x.ArchitectureFamilyId == architectureFamilyId &&
                x.TensorGroupProfileId == tensorGroupProfileId &&
                x.AiModelHashId == aiModelHashId &&
                x.ImatrixDefinitionId == imatrixDefinitionId &&
                x.HardwareFingerprint == key.HardwareFingerprint &&
                x.QuantizedModelFingerprint == key.QuantizedModelFingerprint &&
                x.QuantizationKey == key.QuantizationKey &&
                x.DiscoveryTokenTarget == key.DiscoveryTokenTarget, ct);

        string slotsJson = plan.UsesGpu
            ? BenchmarkTopologyCacheCodec.Serialize(
                plan.MaxCandidateNgl,
                plan.IndependentMaxModelSizeBytes,
                plan.SharedProfile,
                plan.IndependentProfile)
            : "[]";
        var now = DateTime.UtcNow;

        if (existing == null)
        {
            existing = new ExecutionPlanProbeCache
            {
                ArchitectureFamilyId = architectureFamilyId,
                TensorGroupProfileId = tensorGroupProfileId,
                AiModelHashId = aiModelHashId,
                ImatrixDefinitionId = imatrixDefinitionId,
                HardwareFingerprint = key.HardwareFingerprint,
                QuantizedModelFingerprint = key.QuantizedModelFingerprint,
                QuantizationKey = key.QuantizationKey,
                DiscoveryTokenTarget = key.DiscoveryTokenTarget,
                CreatedUtc = now
            };

            db.ExecutionPlanProbeCaches.Add(existing);
        }

        existing.StaticNgl = plan.StaticNgl;
        existing.UsesGpu = plan.UsesGpu;
        existing.GroupSize = plan.GroupSize;
        existing.SlotsJson = slotsJson;
        existing.ProbeSchemaVersion = plan.ProbeSchemaVersion;
        existing.Q8ModelSizeBytes = plan.Q8ModelSizeBytes;
        existing.Q8StableNgl = plan.Q8StableNgl;
        existing.NativeModelSizeBytes = plan.NativeModelSizeBytes;
        existing.NativeStableNgl = plan.NativeStableNgl;
        existing.NativeQuantizationKey = plan.NativeQuantizationKey;
        existing.MaxCandidateNgl = plan.MaxCandidateNgl;
        existing.GpuMemoryLimitsJson = plan.GpuMemoryLimitsJson;
        existing.TensorSplitJson = plan.TensorSplitJson;
        existing.UpdatedUtc = now;

        await db.SaveChangesAsync(ct);
    }

    private static string RocmPlacementIdentity()
    {
        var hardware = Config.Current.Hardware;
        if (hardware.BenchmarkRocmDeviceUuid is { } explicitUuid)
            return $"|rocm-device:{explicitUuid}";
        return SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(hardware) is { } discovered
            ? $"|rocm-auto-pin-v1:{discovered}"
            : string.Empty;
    }

    private static ExecutionPlanCacheKey BuildExecutionPlanCacheKey(
        string planModelPath,
        int discoveryTokenTarget,
        string quantizationKey)
    {
        string quantizedModelFingerprint = BuildQuantizedModelFingerprint(quantizationKey);

        var sys = Cache.SysInfo;
        string hardwareFingerprint = sys == null
            ? $"unknown-hardware|llama:{BuildLlamaRuntimeFingerprint()}"
            : string.Join("|", new[]
            {
                $"threads:{sys.ThreadCount}",
                $"ram:{sys.RamGb:F2}",
                $"gpu:{string.Join(";", sys.GpuInfo.Select(g => $"{g.GpuVendor}:{g.GpuName}:{g.VramGb:F2}:{g.UniqueId ?? "none"}"))}",
                $"llama:{BuildLlamaRuntimeFingerprint()}"
            });

        if (Config.Current.Hardware.BenchmarkGpuIndex is int selectedIndex)
            hardwareFingerprint += $"|benchmark-gpu:{selectedIndex}";
        hardwareFingerprint += RocmPlacementIdentity();
        hardwareFingerprint = WithOffloadCapIdentity(
            BenchmarkCommands.WithPlacementIdentity(BenchmarkCommands.WithInheritedRocmBlasIdentity(hardwareFingerprint + LoadIdentity),
                Config.Current.Hardware.BenchmarkLazyMode),
            Config.Current.Hardware.BenchmarkMaxOffloadLayers);
        if (Config.Current.Hardware.BenchmarkMaxOffloadLayers != null)
            hardwareFingerprint += "|capped-placement-report-v1";
        if (Config.Current.Hardware.RequireLazyComponentPlacement)
            hardwareFingerprint += "|measured-lazy-probe-v1:" + BenchmarkEvidenceService.HashJson(Config.ExactSourceComponentTensorNames);

        return new ExecutionPlanCacheKey(
            hardwareFingerprint,
            quantizedModelFingerprint,
            quantizationKey,
            discoveryTokenTarget,
            planModelPath);
    }

    private static string BuildLlamaRuntimeFingerprint()
    {
        try
        {
            var bins = new LlamaBinaries(Cache.LlamaRoot);
            var ppl = new FileInfo(bins.Ppl);
            if (!ppl.Exists)
                return "missing";

            return $"ppl:{ppl.Length}:{ppl.LastWriteTimeUtc.Ticks}";
        }
        catch
        {
            return "unknown";
        }
    }

    private static string BuildQuantizedModelFingerprint(string quantizationKey)
    {
        if (string.IsNullOrWhiteSpace(Cache.CurrentModelId))
            throw new InvalidOperationException("Cache.CurrentModelId is not set.");

        string imatrix = Cache.IsImatrixAvailable ? (Cache.ActiveImatrixIdentityHash ?? "imatrix-unknown") : "no-imatrix";
        string family = string.IsNullOrWhiteSpace(Cache.CurrentArchitectureFamilyName) ? Cache.CurrentModelId : Cache.CurrentArchitectureFamilyNormalizedName;
        return $"family:{family}|model:{Cache.CurrentModelId}|imatrix:{imatrix}|quant:{quantizationKey}";
    }

    private static string SerializeGpuMemoryLimits()
    {
        var ordered = Cache.GpuMemoryLimitsGb
            .OrderBy(x => x.Key)
            .ToDictionary(x => x.Key, x => x.Value);
        return JsonSerializer.Serialize(ordered);
    }

    private static string SerializeTensorSplitMap(IReadOnlyList<BenchmarkSlot> slots)
    {
        var map = slots
            .Where(s => s.UsesGpu && s.DeviceIndices.Length > 1)
            .ToDictionary(
                s => s.DisplayName,
                s => BuildTensorSplitArgs(s, LlamaGpuTool.CommonCli).Trim(),
                StringComparer.Ordinal);
        return JsonSerializer.Serialize(map);
    }

    private static string BuildTensorSplitArgs(BenchmarkSlot slot, LlamaGpuTool tool)
    {
        try
        {
            return LlamaGpuArgumentBuilder.BuildTensorSplitArgs(
                slot.DeviceIndices,
                Cache.GpuMemoryLimitsGb,
                tool);
        }
        catch (InvalidOperationException ex)
        {
            throw new InvalidOperationException(
                $"Invalid tensor split for slot {slot.DisplayName}: {ex.Message}", ex);
        }
    }

    private static async Task<uint> GetOrCreateAiModelHashIdAsync(MagicQuantContext db, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(Cache.CurrentModelId))
            throw new InvalidOperationException("Cache.CurrentModelId is not set.");

        var model = await db.AiModelHashes.FirstOrDefaultAsync(x => x.UniqueHash == Cache.CurrentModelId, ct);
        if (model == null)
        {
            model = new AiModelHash { UniqueHash = Cache.CurrentModelId };
            db.AiModelHashes.Add(model);
            await db.SaveChangesAsync(ct);
        }

        return model.Id;
    }

    private async Task<bool> ProbeLlamaBenchAtFixedNglAsync(
        string modelPath,
        BenchmarkSlot slot,
        int fixedNgl,
        string probeRoot)
    {
        if (slot.UsesGpu)
            EnsureOffloadRequestWithinCap(fixedNgl, Config.Current.Hardware.BenchmarkMaxOffloadLayers);

        string logFile = Path.Combine(
            probeRoot,
            $"probe_llamabench_slot{slot.SlotId}_g{slot.DeviceCount}_ngl{fixedNgl}.md");

        var cmd = BenchmarkCommands.Bench(_bins.Bench, modelPath, slot.UsesGpu,
            fixedNgl, BuildTensorSplitArgs(slot, LlamaGpuTool.LlamaBench), lazyMode: Config.Current.Hardware.BenchmarkLazyMode);

        var result = await RunNativeCommandAsync(cmd, logFile, slot.BuildProcessEnv());

        if (!result.Success)
            return false;

        try
        {
            var parsed = BenchmarkLogParser.ParseLlamaBench(logFile);
            return parsed.Tps.HasValue && parsed.Tps.Value > 0;
        }
        catch
        {
            return false;
        }
    }

    private async Task<bool> ProbePerplexityAtFixedNglAsync(
        string modelPath,
        BenchmarkSlot slot,
        int fixedNgl,
        string corpusPath,
        string probeRoot)
    {
        if (slot.UsesGpu)
            EnsureOffloadRequestWithinCap(fixedNgl, Config.Current.Hardware.BenchmarkMaxOffloadLayers);

        string logFile = Path.Combine(
            probeRoot,
            $"probe_ppl_general_slot{slot.SlotId}_g{slot.DeviceCount}_ngl{fixedNgl}.log");

        bool confirmOffload = slot.UsesGpu && fixedNgl > 0 &&
            (Config.Current.Hardware.BenchmarkMaxOffloadLayers != null || UsesMeasuredComponentOffloadLimit());
        var cmd = BenchmarkCommands.Perplexity(_bins.Ppl, modelPath, corpusPath, slot.UsesGpu,
            fixedNgl, BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli),
            lazyMode: Config.Current.Hardware.BenchmarkLazyMode,
            reportPlacement: confirmOffload || Config.Current.Hardware.RequireLazyComponentPlacement);

        var result = await RunNativeCommandAsync(cmd, logFile, slot.BuildProcessEnv());

        if (!result.Success)
            return false;

        if ((confirmOffload && BenchmarkLogParser.ReadActualOffloadLayers(File.ReadLines(logFile)) != fixedNgl) ||
            (Config.Current.Hardware.RequireLazyComponentPlacement && !ConfirmsLazyComponentPlacement(logFile)))
            return false;

        try
        {
            var parsed = BenchmarkLogParser.ParsePerplexity(logFile, allowMissingKld: true);
            return parsed.Ppl > 0;
        }
        catch
        {
            return false;
        }
    }

    private static async ValueTask<GpuResourceScheduler.GpuResourceLease> AcquireBenchmarkSlotAsync(
        ulong modelSizeBytes,
        bool allowIndependentTopology,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        var slots = ResolveBenchmarkSlots(modelSizeBytes, allowIndependentTopology);
        var hardware = Config.Current.Hardware;
        SameDeviceGpuAdmission? admission = null;
        if (hardware.BenchmarkConcurrentEvaluators && slots.Count == 1 &&
            slots[0].DeviceIndices is [int device] && device == (hardware.BenchmarkGpuIndex ?? 0) &&
            SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(hardware) is { } uuid &&
            SelectedTensorGraphBenchmark.ResolveRocmPlacement(uuid) is { } placement)
            admission = LiveEvaluatorAdmission.TryCreate(placement, uuid, modelSizeBytes,
                hardware.SelectedHostPressureTargetPercent ?? 90);

        return await _resourceScheduler.AcquireAsync(slots, ct, admission);
    }

    private static IReadOnlyList<BenchmarkSlot> ResolveBenchmarkSlots(ulong modelSizeBytes, bool allowIndependentTopology)
    {
        var plan = _currentPlan ?? throw new InvalidOperationException(
            "Benchmark execution plan has not been initialized. Call EnsureExecutionPlanAsync() first.");
        bool useIndependentTopology = BenchmarkGpuPlanner.ShouldUseIndependentTopology(
            modelSizeBytes, plan.IndependentMaxModelSizeBytes, plan.IndependentProfile.Slots.Count,
            allowIndependentTopology);
        return useIndependentTopology
            ? BenchmarkGpuPlanner.RankIndependentSlotsForModel(plan.IndependentProfile.Slots,
                plan.Q8ModelSizeBytes, plan.MaxCandidateNgl, modelSizeBytes)
            : plan.SharedProfile.Slots;
    }

    // ----------------------------------------------------------------
    // Public entry points
    // ----------------------------------------------------------------

    private static bool IsNativeBaseModel(HybridQuant quantConfig)
    {
        return quantConfig.BaseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId && quantConfig.Tensors.Count == 0;
    }

    private static IReadOnlyCollection<string> ResolveRequestedDomains(
        HybridQuant quantConfig,
        IReadOnlyCollection<string>? domainsOverride)
    {
        if (domainsOverride != null && domainsOverride.Count > 0)
        {
            return domainsOverride
                .Select(x => x.Trim().ToLowerInvariant())
                .Where(x => !string.IsNullOrWhiteSpace(x))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToArray();
        }

        return IsNativeBaseModel(quantConfig) ? BaseDomains : SampleDomains;
    }

    private static ulong TryGetModelSize(string modelPath)
    {
        return File.Exists(modelPath) ? (ulong)new FileInfo(modelPath).Length : 0UL;
    }

    private int ResolveDynamicNglForModel(ulong modelSizeBytes, BenchmarkSlot slot)
    {
        if (_currentPlan == null || !_currentPlan.UsesGpu || !slot.UsesGpu)
            return 0;

        int? cap = Config.Current.Hardware.BenchmarkMaxOffloadLayers;
        if (UsesMeasuredComponentOffloadLimit())
            return ResolveMeasuredComponentOffloadLimit(_currentPlan.NativeStableNgl,
                slot.Q8StableNgl > 0 ? slot.Q8StableNgl : _currentPlan.Q8StableNgl, cap);

        if (modelSizeBytes == 0 || _currentPlan.Q8ModelSizeBytes == 0 || _currentPlan.Q8StableNgl <= 0)
            return ApplyOffloadCap(_currentPlan.StaticNgl, cap);

        int maxNgl = ApplyOffloadCap(
            _currentPlan.MaxCandidateNgl > 0 ? _currentPlan.MaxCandidateNgl : _currentPlan.StaticNgl, cap);
        int slotQ8StableNgl = slot.Q8StableNgl > 0
            ? slot.Q8StableNgl
            : _currentPlan.Q8StableNgl;

        if (modelSizeBytes <= _currentPlan.Q8ModelSizeBytes)
        {
            return BenchmarkGpuPlanner.ResolveNglForModel(
                _currentPlan.Q8ModelSizeBytes,
                slotQ8StableNgl,
                maxNgl,
                modelSizeBytes);
        }

        double estimateRaw;
        if (_currentPlan.NativeModelSizeBytes > _currentPlan.Q8ModelSizeBytes && _currentPlan.NativeStableNgl > 0 && modelSizeBytes < _currentPlan.NativeModelSizeBytes)
        {
            double t = (modelSizeBytes - _currentPlan.Q8ModelSizeBytes) / (double)(_currentPlan.NativeModelSizeBytes - _currentPlan.Q8ModelSizeBytes);
            estimateRaw = Math.Floor(slotQ8StableNgl + ((_currentPlan.NativeStableNgl - slotQ8StableNgl) * t));
        }
        else if (_currentPlan.NativeModelSizeBytes > 0 && _currentPlan.NativeStableNgl > 0)
        {
            estimateRaw = Math.Floor(_currentPlan.NativeStableNgl * (_currentPlan.NativeModelSizeBytes / (double)modelSizeBytes));
            estimateRaw = Math.Min(estimateRaw, _currentPlan.NativeStableNgl);
        }
        else
        {
            estimateRaw = Math.Floor(slotQ8StableNgl * (_currentPlan.Q8ModelSizeBytes / (double)modelSizeBytes));
        }

        int estimate = (int)Math.Clamp(estimateRaw, 0, maxNgl);
        return Math.Max(0, Math.Min(estimate, maxNgl));
    }

    internal static int ApplyOffloadCap(int proposedLayers, int? cap) =>
        Math.Max(0, Math.Min(proposedLayers, cap ?? int.MaxValue));

    internal static bool ConfirmsLazyComponentPlacement(string logPath) =>
        ConfirmsLazyComponentPlacement(File.ReadLines(logPath), Config.ExactSourceComponentTensorNames);

    internal static bool ConfirmsLazyComponentPlacement(IEnumerable<string> log, IReadOnlyCollection<string> names)
    {
        var placement = BenchmarkLogParser.ParseLoaderPlacement(log, names);
        return names.Count > 0 && names.All(name =>
            placement.Components.TryGetValue(name, out var value) && value == "lazy-read-reported");
    }

    private static bool UsesMeasuredComponentOffloadLimit() =>
        Config.Current.Discovery.ExcludeExactSourceComponent && Config.Current.Hardware.RequireLazyComponentPlacement;

    internal static int ResolveMeasuredComponentOffloadLimit(int nativeStableLayers, int carrierStableLayers, int? cap)
    {
        if (nativeStableLayers <= 0 || carrierStableLayers <= 0)
            throw new InvalidOperationException("Component-aware GPU scheduling requires successful native and carrier offload probes.");
        return ApplyOffloadCap(Math.Min(nativeStableLayers, carrierStableLayers), cap);
    }

    internal static void EnsureOffloadRequestWithinCap(int requestedLayers, int? cap)
    {
        if (cap is int ceiling && requestedLayers > ceiling)
            throw new InvalidOperationException($"Requested {requestedLayers} GPU layers exceeds the configured {ceiling}-layer ceiling.");
    }

    internal static string WithOffloadCapIdentity(string identity, int? cap) =>
        cap is int value ? $"{identity}|offload-cap:{value.ToString(CultureInfo.InvariantCulture)}" : identity;

    private static List<int> BuildNglFallbackList(int startNgl)
    {
        var result = new List<int> { Math.Max(0, startNgl) };
        result.AddRange(Enumerable.Range(Math.Max(1, startNgl - 4), Math.Min(4, Math.Max(0, startNgl - 1)))
            .Reverse());
        result.AddRange(LegacyNglFallbacks.Where(x => x < startNgl).OrderByDescending(x => x));
        if (!result.Contains(0))
            result.Add(0);

        return result.Distinct().ToList();
    }

    private static bool HasMeaningfulKld(double? kld)
    {
        return kld.HasValue &&
               double.IsFinite(kld.Value) &&
               kld.Value >= 0;
    }

    public async Task<bool> TryReuseExistingBenchmarksAsync(
        HybridQuant quantConfig,
        string modelPath,
        string benchDir,
        string? klLogitsDir,
        IReadOnlyCollection<string>? domainsOverride = null,
        bool allowIndependentGpuTopology = true)
    {
        if (Config.Current.Discovery.ForceFreshCandidateScores && quantConfig.BaseQuant.UniqueId != BaselineQuants.NativeSourceUniqueId)
            return false;

        var requestedDomains = ResolveRequestedDomains(quantConfig, domainsOverride);
        bool requireKld = BenchmarkEvidenceService.RequiresComparison(quantConfig, klLogitsDir, saveLogits: false);

        BenchmarkResult? reused = (Config.Current.Hardware.BenchmarkPacedReadLibrary == null ||
            Config.Current.Hardware.BenchmarkSelectedPacedReadLibrary != null) && string.IsNullOrEmpty(modelPath)
            ? await BenchmarkEvidenceService.TryReadCompatibleSelectedResultAsync(quantConfig, benchDir, requestedDomains,
                allowIndependentGpuTopology, MagicQuant.Runtime.RunCancellation.Token)
            : null;
        reused ??= await BenchmarkEvidenceService.TryReadCompatibleResultAsync(
            quantConfig, modelPath, benchDir, klLogitsDir, requestedDomains,
            saveLogits: false, allowIndependentGpuTopology: allowIndependentGpuTopology,
            ct: MagicQuant.Runtime.RunCancellation.Token);
        if (reused == null)
        {
            return false;
        }

        if (SourcePreservationResourceReceipt.RequiredForDiscovery &&
            await SourcePreservationResourceReceipt.TryReadAsync(benchDir, reused, MagicQuant.Runtime.RunCancellation.Token) == null)
            return false;

        if (!reused.ModelSizeBytes.HasValue || reused.ModelSizeBytes.Value == 0)
        {
            var actualSize = TryGetModelSize(modelPath);
            if (actualSize > 0)
                reused.ModelSizeBytes = actualSize;
        }

        if (!reused.ModelSizeBytes.HasValue || reused.ModelSizeBytes.Value == 0)
        {
            // Reuse cannot safely persist DB truth with unknown size.
            // This is expected for transient scratch samples where modelPath may be intentionally empty.
            return false;
        }

        using var db = new MagicQuantContext();

        var identity = await GetOrCreateBenchmarkIdentityAsync(db, quantConfig);
        await SaveBenchmarkToDbAsync(
            db: db,
            model: identity.AiModelHash,
            combo: identity.TensorCombo,
            imatrixDefinitionId: identity.ImatrixDefinitionId,
            res: reused,
            modelPath: modelPath,
            executedRunTimings: new List<PendingBenchmarkRunTiming>());

        // Both hit paths loaded this exact metrics file. Preserve its stamp and provenance.

        return true;
    }

    internal async Task<bool> TryReuseEquivalentMeasurementAsync(HybridQuant sourceQuant, string sourceEvidenceIdentity,
        HybridQuant targetQuant, string targetDirectory, string logitsDirectory, bool allowIndependentGpuTopology,
        CancellationToken ct)
    {
        if (Config.Current.Discovery.ForceFreshCandidateScores || Cache.SuppressBenchmarkPersistence ||
            CurrentExecutionPlanFingerprint().StartsWith("undiscovered", StringComparison.Ordinal))
            return false;

        var source = await BenchmarkEvidenceService.ReadCurrentAsync(sourceQuant, sourceEvidenceIdentity, ct, SampleDomains);
        if (source is not { } measured || measured.Result.Evidence is not { } evidence ||
            evidence.AllowIndependentGpuTopology != allowIndependentGpuTopology)
            return false;

        var target = await BenchmarkEvidenceService.CreateAsync(targetQuant, string.Empty, targetDirectory,
            logitsDirectory, SampleDomains, evidence.TokenTarget, saveLogits: false, allowIndependentGpuTopology, ct);
        if (!await BenchmarkEvidenceService.BindEquivalentMeasurementAsync(evidence, target, measured.BenchmarkDirectory, targetDirectory, ct))
            return false;

        var equivalent = new BenchmarkResult
        {
            Evidence = target,
            ModelSizeBytes = measured.Result.ModelSizeBytes,
            Perplexity = measured.Result.Perplexity,
            LlamaBench = measured.Result.LlamaBench,
        };
        var sourceResource = await SourcePreservationResourceReceipt.TryReadAsync(
            measured.BenchmarkDirectory, measured.Result, ct);
        if (SourcePreservationResourceReceipt.RequiredForDiscovery && sourceResource == null)
            return false;

        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(targetDirectory, ct);
        if (sourceResource != null)
            await BenchmarkEvidenceService.AtomicWriteAsync(
                Path.Combine(targetDirectory, SourcePreservationResourceReceipt.FileName),
                sourceResource.ForEquivalentMeasurement(measured.Result, equivalent), ct);
        await WriteMetricsJsonAsync(targetDirectory, equivalent);

        await using var db = new MagicQuantContext();
        var identity = await GetOrCreateBenchmarkIdentityAsync(db, targetQuant, ct);
        await SaveBenchmarkToDbAsync(db, identity.AiModelHash, identity.TensorCombo, identity.ImatrixDefinitionId,
            equivalent, string.Empty, []);
        return true;
    }

    public async Task<BenchmarkResult> RunAllBenchmarksAsync(
        HybridQuant quantConfig,
        string modelPath,
        string benchDir,
        int tokenTarget = 32768,
        int? startNgl = null,
        string? klLogitsDir = null,
        bool saveLogits = false,
        IReadOnlyCollection<string>? domainsOverride = null,
        bool allowIndependentGpuTopology = true,
        bool forceRebenchmark = false,
        IReadOnlyDictionary<string, string>? corpusOverrides = null)
    {
        forceRebenchmark |= !saveLogits && quantConfig.BaseQuant.UniqueId != BaselineQuants.NativeSourceUniqueId &&
            Config.Current.Discovery.ForceFreshCandidateScores;
        Directory.CreateDirectory(benchDir);

        var requestedDomains = ResolveRequestedDomains(quantConfig, domainsOverride);
        bool requireKld = BenchmarkEvidenceService.RequiresComparison(quantConfig, klLogitsDir, saveLogits);
        var evidence = await PrepareBenchmarkEvidenceAsync(quantConfig, modelPath, benchDir,
            klLogitsDir, requestedDomains, tokenTarget, saveLogits, allowIndependentGpuTopology, corpusOverrides);

        if (Cache.SuppressBenchmarkPersistence)
        {
            return await RunAllBenchmarksTransientAsync(
                quantConfig: quantConfig,
                modelPath: modelPath,
                benchDir: benchDir,
                tokenTarget: tokenTarget,
                klLogitsDir: klLogitsDir,
                saveLogits: saveLogits,
                requestedDomains: requestedDomains,
                requireKld: requireKld,
                allowIndependentGpuTopology: allowIndependentGpuTopology,
                evidence: evidence,
                forceRebenchmark: forceRebenchmark,
                corpusOverrides: corpusOverrides);
        }

        using var db = new MagicQuantContext();

        var identity = await GetOrCreateBenchmarkIdentityAsync(db, quantConfig);
        var aiModelHash = identity.AiModelHash;
        var tensorCombo = identity.TensorCombo;

        // A DB row alone does not identify a corpus, evaluator or artifact. Only a
        // compatible content envelope may hydrate the current DB identity.
        var reused = forceRebenchmark ? null : await BenchmarkEvidenceService.TryReadCompatibleResultAsync(
            quantConfig, modelPath, benchDir, klLogitsDir, requestedDomains, tokenTarget,
            saveLogits, allowIndependentGpuTopology, MagicQuant.Runtime.RunCancellation.Token, corpusOverrides);
        if (reused != null)
        {
            await SaveBenchmarkToDbAsync(db, aiModelHash, tensorCombo, identity.ImatrixDefinitionId,
                reused, modelPath, new List<PendingBenchmarkRunTiming>());
            return reused;
        }

        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(benchDir, MagicQuant.Runtime.RunCancellation.Token);

        // 3. Real execution: fixed slot + fixed ngl
        if (_currentPlan == null)
        {
            throw new InvalidOperationException(
                "No benchmark execution plan has been discovered yet. " +
                "You must call EnsureExecutionPlanAsync() with the pure Q8 model first.");
        }

        Guid benchmarkId = await EnsureBenchmarkPlaceholderAsync(db,
            TensorGroupProfileService.RequireCurrentArchitectureFamilyId(), TensorGroupProfileService.RequireCurrentProfileId(),
            aiModelHash.Id, identity.ImatrixDefinitionId, tensorCombo.Id, RunCancellation.Token);

        ulong modelSizeBytes = TryGetModelSize(modelPath);
        var gpuQueueClock = Stopwatch.StartNew();
        await using var slotLease = await AcquireBenchmarkSlotAsync(
            modelSizeBytes,
            allowIndependentGpuTopology);
        gpuQueueClock.Stop();
        var slot = slotLease.Slot;

        int initialNgl = ResolveDynamicNglForModel(modelSizeBytes, slot);
        var runtimeNgl = new RuntimeNglState
        {
            CurrentNgl = initialNgl,
            LastSuccessfulNgl = initialNgl
        };
        AnsiConsole.MarkupLine(
            $"[grey]Dynamic NGL:[/] model={Markup.Escape(Path.GetFileName(modelPath))}, size={(modelSizeBytes / 1024d / 1024d / 1024d):F2} GB, probe={Markup.Escape(_currentPlanQuantizationKey)} {(_currentPlan.Q8ModelSizeBytes / 1024d / 1024d / 1024d):F2} GB/{_currentPlan.Q8StableNgl}, native={(_currentPlan.NativeModelSizeBytes / 1024d / 1024d / 1024d):F2} GB/{_currentPlan.NativeStableNgl}, slot={Markup.Escape(slot.DisplayName)}, chosen={initialNgl}");

        var result = new BenchmarkResult
        {
            Evidence = evidence,
            StageMilliseconds = new Dictionary<string, double> { ["gpu_queue_wait"] = gpuQueueClock.Elapsed.TotalMilliseconds },
            ModelSizeBytes = modelSizeBytes
        };

        var executedRunTimings = new List<PendingBenchmarkRunTiming>();

        // Disabled for now. Too many variables that're annoying to track
        result.LlamaBench = new LlamaBenchMetrics
        {
            LogPath = null,
            Backend = slot.UsesGpu ? "disabled" : "cpu-disabled",
            Ngl = runtimeNgl.CurrentNgl,
            Test = "disabled",
            Tps = 0
        };

        var corporaRoot = Path.Combine(Path.GetDirectoryName(benchDir)!, "_ppl_corpora");
        Directory.CreateDirectory(corporaRoot);

        if (saveLogits && !string.IsNullOrEmpty(klLogitsDir))
            Directory.CreateDirectory(klLogitsDir);

        foreach (var domain in requestedDomains)
        {
            string corpusPath = BenchmarkEvidenceService.ResolveCorpusPath(benchDir, domain, corpusOverrides);

            bool resumableReference = saveLogits && !forceRebenchmark && klLogitsDir != null &&
                Config.Current.Hardware.BenchmarkPacedReadLibrary != null;
            string referenceLog = Path.Combine(benchDir, $"perplexity_{domain}.log");
            var cancellation = RunCancellation.Token;
            if (resumableReference && await BenchmarkEvidenceService.CanResumeReferenceDomainAsync(
                    evidence.Domains[domain], klLogitsDir!, domain, referenceLog, runtimeNgl.CurrentNgl,
                    slot.DeviceIndices, cancellation))
            {
                result.Perplexity[domain] = BenchmarkLogParser.ParsePerplexity(referenceLog, allowMissingKld: true);
                AnsiConsole.MarkupLine($"[green]Reused verified native reference ({Markup.Escape(domain)}).[/]");
                continue;
            }

            DateTime startedUtc = DateTime.UtcNow;
            var sw = Stopwatch.StartNew();

            try
            {
                AnsiConsole.MarkupLine(
                    $"[yellow]Running Perplexity ({Markup.Escape(domain)})[/] [grey]({Markup.Escape(slot.DisplayName)}, ngl={runtimeNgl.CurrentNgl})[/]");

                var metrics = await RunPplBenchmarkWithNglFallbackAsync(
                    modelPath: modelPath,
                    benchDir: benchDir,
                    domain: domain,
                    corpusPath: corpusPath,
                    slot: slot,
                    runtimeNgl: runtimeNgl,
                    klLogitsDir: klLogitsDir,
                    saveLogits: saveLogits);

                if (requireKld && !HasMeaningfulKld(metrics.Kld))
                {
                    throw new InvalidOperationException(
                        $"Non-base benchmark produced invalid KLD for domain '{domain}'. " +
                        $"KLD must be finite and nonnegative. Parsed value: {(metrics.Kld.HasValue ? metrics.Kld.Value.ToString(CultureInfo.InvariantCulture) : "null")}");
                }

                sw.Stop();
                result.StageMilliseconds[$"perplexity_{domain}_process_total"] = sw.Elapsed.TotalMilliseconds;

                if (saveLogits && !string.IsNullOrWhiteSpace(klLogitsDir))
                {
                    if (resumableReference)
                        await BenchmarkEvidenceService.ValidateExecutionInputsAsync(evidence, quantConfig, modelPath,
                            benchDir, klLogitsDir, requestedDomains, corpusOverrides, cancellation);
                    await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(evidence, klLogitsDir, domain,
                        cancellation, ReadActualPerplexityOffload(benchDir, domain), slot.DeviceIndices,
                        completedLog: resumableReference ? referenceLog : null);
                }
                result.Perplexity[domain] = metrics;
                result.LlamaBench.Ngl = runtimeNgl.LastSuccessfulNgl;

                executedRunTimings.Add(new PendingBenchmarkRunTiming
                {
                    Domain = domain,
                    Category = DomainToCategory(domain),
                    StartedUtc = startedUtc,
                    CompletedUtc = DateTime.UtcNow,
                    Succeeded = true,
                    Error = null
                });
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                sw.Stop();

                if (!Cache.SuppressBenchmarkPersistence)
                {
                    await PersistFailedBenchmarkRunAsync(
                        db: db,
                        aiModelHashId: aiModelHash.Id,
                        tensorComboId: tensorCombo.Id,
                        aiBenchmarkId: benchmarkId,
                        imatrixDefinitionId: identity.ImatrixDefinitionId,
                        category: DomainToCategory(domain),
                        startedUtc: startedUtc,
                        completedUtc: DateTime.UtcNow,
                        error: ex.ToString());
                }

                throw;
            }
        }

        await BenchmarkEvidenceService.ValidateExecutionInputsAsync(evidence, quantConfig, modelPath,
            benchDir, klLogitsDir, requestedDomains, corpusOverrides, MagicQuant.Runtime.RunCancellation.Token);
        await WriteMetricsJsonAsync(benchDir, result);

        await SaveBenchmarkToDbAsync(
            db: db,
            model: aiModelHash,
            combo: tensorCombo,
            imatrixDefinitionId: identity.ImatrixDefinitionId,
            res: result,
            modelPath: modelPath,
            executedRunTimings: executedRunTimings);

        return result;
    }


    internal static void ConfigureFixedRehearsalRoute(string nativePath)
    {
        var config = Config.Current;
        if (config.QualifiedRehearsal?.UseFixedSingleGpuRoute != true ||
            config.Hardware.BenchmarkGpuIndex is not int device ||
            config.Hardware.BenchmarkMaxOffloadLayers is not int layers)
            throw new InvalidOperationException("Fixed rehearsal routing requires an explicit GPU and layer count.");

        ConfigureFixedSingleGpuPlan(nativePath, device, layers, "fixed-rehearsal");
    }

    internal static void ConfigureFixedProductionRoute(string nativePath)
    {
        var hardware = Config.Current.Hardware;
        if (hardware.BenchmarkGpuIndex is not int device || hardware.BenchmarkFixedOffloadLayers is not int layers)
            throw new InvalidOperationException("Fixed production routing requires an explicit GPU and layer count.");
        ConfigureFixedSingleGpuPlan(nativePath, device, layers, "fixed-production");
    }

    private static void ConfigureFixedSingleGpuPlan(string nativePath, int device, int layers, string mode)
    {
        var hardware = Config.Current.Hardware;
        var slot = new BenchmarkSlot(0, mode, [device], layers, []);
        _ = BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli);
        lock (SlotSync)
        {
            _currentPlan = new BenchmarkExecutionPlan(nativePath, layers, true, 1, [slot], MaxCandidateNgl: layers);
            _currentPlanLazyMode = hardware.BenchmarkLazyMode;
            _currentPlanOffloadCap = hardware.BenchmarkMaxOffloadLayers;
            _currentPlanLoadIdentity = PlanLoadIdentity;
            _currentPlanQuantizationKey = mode;
            _resourceScheduler = new GpuResourceScheduler();
        }
    }

    internal async Task PrepareFixedRehearsalReferenceAsync(
        string nativePath, string benchDirectory, string referenceDirectory, string corpus, int tokenTarget, CancellationToken ct)
    {
        var config = Config.Current;
        if (config.QualifiedRehearsal?.PrepareReferenceOnly != true)
            throw new InvalidOperationException("Rehearsal reference preparation is disabled.");
        EnsureQualifiedCandidateBenchmarkRoute();
        int layers = config.Hardware.BenchmarkMaxOffloadLayers!.Value;
        var quant = HybridQuant.CreatePureBaseline(BaselineQuants.GetBF16Quant());
        var domains = new[] { "general" };
        var corpora = new Dictionary<string, string> { ["general"] = corpus };
        Directory.CreateDirectory(benchDirectory);
        referenceDirectory = Path.GetFullPath(referenceDirectory);
        string staging = Path.Combine(Path.GetDirectoryName(referenceDirectory)!, $".reference-{Guid.NewGuid():N}");
        Directory.CreateDirectory(staging);
        try
        {
            var evidence = await BenchmarkEvidenceService.CreateAsync(quant, nativePath, benchDirectory,
                staging, domains, tokenTarget, saveLogits: true, allowIndependentGpuTopology: false,
                ct: ct, corpusOverrides: corpora);
            await RunAllBenchmarksTransientAsync(quant, nativePath, benchDirectory, tokenTarget, staging,
                saveLogits: true, domains, requireKld: false, allowIndependentGpuTopology: false, evidence,
                forceRebenchmark: true, corpora, fixedNgl: layers);
            Directory.Move(staging, referenceDirectory);
        }
        finally
        {
            if (Directory.Exists(staging))
                Directory.Delete(staging, recursive: true);
        }
    }

    internal static void EnsureQualifiedCandidateBenchmarkRoute()
    {
        int device = Config.Current.Hardware.BenchmarkGpuIndex
            ?? throw new InvalidOperationException("A qualified candidate sample requires an explicit benchmark GPU selection.");
        lock (SlotSync)
        {
            if (_currentPlan == null || _currentPlanLazyMode != Config.Current.Hardware.BenchmarkLazyMode ||
                _currentPlanOffloadCap != Config.Current.Hardware.BenchmarkMaxOffloadLayers ||
                _currentPlanLoadIdentity != PlanLoadIdentity ||
                _currentPlan.SharedProfile.Slots.Count == 0 ||
                _currentPlan.SharedProfile.Slots.Any(slot =>
                    slot.DeviceIndices.Length != 1 || slot.DeviceIndices[0] != device))
                throw new InvalidOperationException("A qualified candidate sample requires a compatible single-device execution plan.");
        }
    }

    internal static async Task<int> ResolveQualifiedReferenceOffloadAsync(
        BenchmarkEvidenceManifest evidence, string referenceLogitsDirectory, CancellationToken ct)
    {
        EnsureQualifiedCandidateBenchmarkRoute();
        int device = Config.Current.Hardware.BenchmarkGpuIndex!.Value;
        int layers = await BenchmarkEvidenceService.ReadQualifiedReferenceOffloadAsync(
            evidence, referenceLogitsDirectory, "general", device, ct);
        lock (SlotSync)
        {
            int maximum = _currentPlan!.MaxCandidateNgl > 0 ? _currentPlan.MaxCandidateNgl : _currentPlan.StaticNgl;
            if (layers > ApplyOffloadCap(maximum, Config.Current.Hardware.BenchmarkMaxOffloadLayers))
                throw new InvalidDataException("The qualified reference offload exceeds the validated execution plan.");
        }
        return layers;
    }

    internal async Task<BenchmarkResult> RunQualifiedCandidateBenchmarkAsync(
        HybridQuant quant, string modelPath, string benchDir, string referenceLogitsDirectory,
        string corpusPath, int tokenTarget, string? qualifiedPayloadIdentity, string? normalizedRecipeIdentity = null)
    {
        EnsureQualifiedCandidateBenchmarkRoute();
        Directory.CreateDirectory(benchDir);
        var domains = new[] { "general" };
        var corpus = new Dictionary<string, string> { ["general"] = corpusPath };
        if (!BenchmarkEvidenceService.RequiresComparison(quant, referenceLogitsDirectory, saveLogits: false))
            throw new InvalidOperationException("A qualified candidate comparison needs a matched numerical reference.");

        var evidence = await PrepareBenchmarkEvidenceAsync(quant, modelPath, benchDir, referenceLogitsDirectory,
            domains, tokenTarget, saveLogits: false, allowIndependentGpuTopology: false, corpus, qualifiedPayloadIdentity, normalizedRecipeIdentity);
        int fixedNgl = await ResolveQualifiedReferenceOffloadAsync(evidence, referenceLogitsDirectory, MagicQuant.Runtime.RunCancellation.Token);
        return await RunAllBenchmarksTransientAsync(quant, modelPath, benchDir, tokenTarget, referenceLogitsDirectory,
            saveLogits: false, domains, requireKld: true, allowIndependentGpuTopology: false, evidence,
            forceRebenchmark: true, corpus, normalizedRecipeIdentity, fixedNgl);
    }

    internal async Task<BenchmarkResult?> TryRunSelectedGraphAsync(HybridQuant quant, TensorInventoryStore store,
        SelectedTensorGraphLoad load, TensorRecipeLayout layout, string benchDir, string logitsDir,
        bool allowIndependentGpuTopology, CancellationToken ct, ModelResourceFootprint? footprint = null,
        SelectedGraphClassCandidate? composition = null,
        Func<BenchmarkEvidenceManifest, (TensorGraphEvaluationContract Route, GraphPositionTrace Trace)?, CancellationToken,
            Task<BenchmarkResult>>? measureOrdinaryControl = null, ProductionGraphConstruction? production = null, string? localMapSource = null, Func<bool>? admitLocal = null)
    {
        if (Config.Current.Hardware.BenchmarkPacedReadLibrary != null &&
            Config.Current.Hardware.BenchmarkSelectedPacedReadLibrary == null)
            return null;

        string? qualificationPath = Config.Current.Source.SelectedGraphQualificationPath;
        string? classPath = Config.Current.Source.SelectedGraphClassQualificationPath;
        bool localMap = localMapSource != null;
        if (localMap && (production != null || composition != null || InactiveMtp.Local?.Source != localMapSource))
            throw new InvalidOperationException("Invalid adaptive graph context.");
        if ((!localMap && production == null && (composition == null ? qualificationPath == null : classPath == null)) ||
            Config.Current.Source.TensorInventoryDirectory is not string inventoryDirectory ||
            (Config.Current.RequiresVerifiedComponentFootprints && footprint == null) || Cache.SuppressBenchmarkPersistence)
            return null;

        using var trace = PipelineTrace.Begin("benchmark.selected");
        string attempts = Path.Combine(inventoryDirectory, "selected-evaluations");
        // Until both ordinary controls pass, keep the class serialized so a
        // fresh score cannot race a suspension. Completed controls are
        // monotonic for this invocation and no longer need the class gate.
        System.Net.Sockets.Socket? classControlClaim = null;
        if (composition != null &&
            (!_verifiedClassSamples.ContainsKey((composition.ClassSha256, true)) ||
             !_verifiedClassSamples.ContainsKey((composition.ClassSha256, false))))
        {
            using var controlQueue = PipelineTrace.Begin("queue.selected-class-control");
            classControlClaim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(
                $"selected-class-control:{Path.GetFullPath(attempts)}:{composition.ClassSha256}", ct);
        }
        using var classClaim = classControlClaim;
        if (composition != null && _suspendedCompositionClasses.ContainsKey(composition.ClassSha256))
        {
            trace?.SetOutcome(new { reason = "class-suspended-by-ordinary-control" });
            return null;
        }
        System.Net.Sockets.Socket? recipeClaim;
        using (PipelineTrace.Begin("queue.selected-recipe"))
            recipeClaim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(
                $"selected-scoring:{Path.GetFullPath(attempts)}:{load.RecipeSha256}", ct);
        using var claim = recipeClaim;
        var clock = Stopwatch.StartNew();
        TensorGraphObservation observation;
        GraphBenchmarkReceipt receipt;
        BenchmarkEvidenceManifest evidence;
        PplMetrics metrics;
        bool reused;
        bool resumedControl;
        double? selectedWallMs = null;
        (string Class, bool WitnessRecipe)? controlKey = null;
        bool requireExactPositions = false;
        try
        {
            IReadOnlyList<SelectedGraphQualification> qualifications = [];
            using (PipelineTrace.Begin("benchmark.selected-qualification-read"))
                if (!localMap && production == null && composition == null)
                    qualifications = await SelectedGraphQualification.ReadSetAsync(qualificationPath!, ct);
            if (!localMap && production == null && composition == null && !qualifications.Any(item => item.Selected.RecipeSha256 == load.RecipeSha256))
            {
                trace?.SetOutcome(new { reason = "no-paired-recipe" });
                return null;
            }

            const string domain = "general";
            string[] domains = [domain];
            const int tokens = BenchmarkEvidenceService.DefaultTokenTarget;
            using (PipelineTrace.Begin("benchmark.selected-evidence-inputs"))
                evidence = await PrepareBenchmarkEvidenceAsync(quant, string.Empty, benchDir, logitsDir, domains,
                    tokens, saveLogits: false, allowIndependentGpuTopology, corpusOverrides: null);
            // Complete file-backed evidence preparation before claiming the GPU.
            string corpus = BenchmarkEvidenceService.ResolveCorpusPath(benchDir, domain);
            string reference = Path.Combine(logitsDir, "kld_logits_general.bin");
            string corpusSha = await BenchmarkEvidenceService.HashGraphInputAsync(corpus, ct);
            string referenceSha = await BenchmarkEvidenceService.HashReferenceLogitsAsync(reference, ct);
            string coordinatesSha;
            using (PipelineTrace.Begin("benchmark.selected-reference-coordinates"))
                coordinatesSha = await GraphReferenceCoordinates.ReadAsync(reference, null, ct);
            string runtimeSha = await BenchmarkEvidenceService.HashGraphInputAsync(_bins.Ppl, ct);
            string toolchainSha = await BenchmarkEvidenceService.ToolchainHashAtPathAsync(_bins.Ppl, ct, exactFileIdentity: true);
            if (referenceSha != evidence.Domains[domain].ReferenceLogitsSha256 ||
                corpusSha != evidence.Domains[domain].CorpusSha256 || toolchainSha != evidence.EvaluatorHash)
                return null;

            ulong modelBytes = checked((ulong)layout.SerializedBytes);
            var slot = ResolveBenchmarkSlots(modelBytes, allowIndependentGpuTopology).FirstOrDefault(candidate =>
                candidate.DeviceIndices is [int device] && device == (Config.Current.Hardware.BenchmarkGpuIndex ?? 0));
            if (slot == null || SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(Config.Current.Hardware) is not string deviceUuid)
                return null;
            int ngl = ResolveDynamicNglForModel(modelBytes, slot);
            var cmd = BenchmarkCommands.Perplexity(_bins.Ppl, load.Primary, corpus, gpu: true, ngl,
                BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli), reference, compareLogits: true,
                lazyMode: Config.Current.Hardware.BenchmarkLazyMode, reportPlacement: true);
            var environment = new Dictionary<string, string>
            {
                ["ROCR_VISIBLE_DEVICES"] = deviceUuid,
            };
            string? pacedOrdinarySettings = Config.Current.Hardware.BenchmarkSelectedPacedReadLibrary != null
                ? BenchmarkCommands.IdentifyOrdinaryRoute(cmd, environment, Config.Current.Hardware)
                : null;
            cmd = await BenchmarkCommands.ApplySelectedPacedLoadAsync(cmd, environment, Config.Current.Hardware, ct);
            var contract = new TensorGraphEvaluationContract(load.RecipeSha256, TensorGraphEvaluationRoute.FreshSelected,
                referenceSha, corpusSha, coordinatesSha, runtimeSha,
                SelectedTensorGraphBenchmark.IdentifySettings(cmd, environment),
                string.Empty, ngl, toolchainSha);
            var portableContract = contract with
            {
                SettingsSha256 = SelectedTensorGraphBenchmark.IdentifyPortableSettings(cmd, environment)
            };
            var qualification = qualifications.SingleOrDefault(item =>
                SelectedGraphQualification.WithoutPlacement(item.Selected) == contract)
                ?? qualifications.SingleOrDefault(item =>
                    SelectedGraphQualification.WithoutPlacement(item.Selected) == portableContract);
            if (localMap)
            {
                string? placement = SelectedTensorGraphBenchmark.ResolveRocmPlacement(deviceUuid);
                if (placement == null || evidence.NativeSourceSha256 != localMapSource ||
                    store.ReadRecipe(load.RecipeSha256)?.PrimarySourceSha256 != localMapSource)
                    return null;
                contract = portableContract with { ExecutionPlacement = placement };
                qualification = null;
            }
            else if (production != null)
            {
                string? placement = SelectedTensorGraphBenchmark.ResolveRocmPlacement(deviceUuid);
                if (placement == null || production.NativeSourceSha256 != evidence.NativeSourceSha256 ||
                    production.NativeMetadataSha256 != layout.ProjectedMetadataSha256 ||
                    store.ReadRecipe(load.RecipeSha256) is not { } recipe ||
                    recipe.PrimarySourceSha256 != production.NativeSourceSha256)
                {
                    trace?.SetOutcome(new { reason = "native-construction-or-live-device-identity-unavailable" });
                    return null;
                }
                contract = portableContract with { ExecutionPlacement = placement };
            }
            else if (composition != null)
            {
                using var check = PipelineTrace.Begin("benchmark.selected-verify-class");
                var manifest = await SelectedGraphClassManifest.ReadAsync(classPath!, ct);
                requireExactPositions = manifest.Architecture == "qwen4exp";
                if (manifest.Identify() != composition.ClassSha256 || !manifest.MatchesEncoder(composition.Invocation) ||
                    (pacedOrdinarySettings != null &&
                     manifest.Witnesses.Any(item => item.Pair.Ordinary.SettingsSha256 != pacedOrdinarySettings)) ||
                    composition.NativeSourceSha256 != evidence.NativeSourceSha256 || !evidence.ImatrixApplied ||
                    store.ReadRecipe(load.RecipeSha256) is not { } recipe)
                    return null;
                var executionClass = manifest.Qualify(store);
                var admitted = executionClass.BindLiveRoute(recipe, contract) ?? executionClass.BindLiveRoute(recipe, portableContract);
                if (admitted == null)
                {
                    trace?.SetOutcome(new { reason = "class-live-route-mismatch" });
                    return null;
                }
                contract = admitted;
                controlKey = (composition.ClassSha256,
                    manifest.Witnesses.Any(item => item.Pair.Selected.RecipeSha256 == load.RecipeSha256));
            }
            else if (qualification == null ||
                     (pacedOrdinarySettings != null && qualification.Ordinary.SettingsSha256 != pacedOrdinarySettings))
            {
                trace?.SetOutcome(new { reason = "no-paired-live-route" });
                AnsiConsole.WriteLine("Selected scoring has no qualification for the current evaluation contract. Using ordinary construction.");
                return null;
            }
            else
            {
                contract = qualification.Selected;
                using (PipelineTrace.Begin("benchmark.selected-verify-pair"))
                    qualification.Verify(store, contract);
            }

            string attemptDirectory = Path.Combine(attempts, contract.Identify().Sha256);
            bool forceFresh = Config.Current.Discovery.ForceFreshCandidateScores;
            TensorGraphObservation? cached;
            using (PipelineTrace.Begin("benchmark.selected-cache-lookup"))
                cached = forceFresh ? null :
                    await SelectedTensorGraphBenchmark.FindReusableObservationAsync(store, contract, attemptDirectory, ct);
            if (localMap && !forceFresh && CarrierReceipts.TryGet(contract, out var imported))
            {
                if (cached == null)
                {
                    cached = imported.Observation;
                    attemptDirectory = imported.Directory;
                }
            }
            reused = cached != null;
            string? pendingIdentity = !forceFresh && !reused && controlKey is { } pendingKey &&
                !_verifiedClassSamples.ContainsKey(pendingKey)
                ? BenchmarkEvidenceService.HashJson(new { Contract = contract, Layout = layout, Composition = composition,
                    Evidence = evidence.IdentityHash })
                : null;
            var pending = pendingIdentity == null ? null :
                await SelectedTensorGraphBenchmark.TryReadPendingControlAsync(attemptDirectory, pendingIdentity, contract, ct);
            resumedControl = pending != null;
            if (reused || pending != null)
            {
                await load.VerifyBackingAsync(ct);
                if (await BenchmarkEvidenceService.HashGraphInputAsync(corpus, ct) != contract.CorpusSha256 ||
                    await BenchmarkEvidenceService.HashReferenceLogitsAsync(reference, ct) != contract.ReferenceSha256 ||
                    await BenchmarkEvidenceService.ToolchainHashAtPathAsync(_bins.Ppl, ct, exactFileIdentity: true)
                        != contract.RuntimeToolchainSha256)
                    return null;
            }
            if ((cached ?? pending) is { } retained)
            {
                observation = retained;
            }
            else
            {
                if (localMap && admitLocal?.Invoke() != true) return null;
                bool concurrent = Config.Current.Hardware.BenchmarkConcurrentEvaluators;
                SameDeviceGpuAdmission? admission = (!localMap && production == null) || !concurrent ? null :
                    LiveEvaluatorAdmission.TryCreate(contract.ExecutionPlacement, deviceUuid, modelBytes,
                        Config.Current.Hardware.SelectedHostPressureTargetPercent ?? 90);
                if (admission != null)
                    Volatile.Write(ref _selectedPreparationAdmission, admission);
                if (concurrent && composition != null &&
                    _verifiedClassSamples.ContainsKey((composition.ClassSha256, true)) &&
                    _verifiedClassSamples.ContainsKey((composition.ClassSha256, false)))
                {
                    admission = SelectedGpuConcurrencyReceipt.TryCreateAdmission(
                        Config.Current.Hardware.SelectedGpuConcurrencyReceiptPath, composition.ClassSha256,
                        environment["ROCR_VISIBLE_DEVICES"], ngl, modelBytes,
                        Config.Current.Hardware.SelectedHostPressureTargetPercent);
                    if (admission != null)
                        Volatile.Write(ref _selectedPreparationAdmission, admission);
                }
                long prefetchBytes = Config.Current.Hardware.SelectedDonorPrefetchMib * 1024L * 1024L;
                if (admission is not { ReservedHostBytes: > 0 })
                    load.AdviseDonorPrefetch(prefetchBytes, ct);
                GpuResourceScheduler.GpuResourceLease lease;
                using (PipelineTrace.Begin("queue.selected-gpu"))
                    lease = await _resourceScheduler.AcquireAsync([slot], ct, admission);
                await using (lease)
                {
                    // A queued, host-budgeted request must not issue speculative
                    // donor I/O before its slot is admitted. Leave the reserved
                    // evaluator headroom intact when pressure changes.
                    if (prefetchBytes > 0 && admission is { ReservedHostBytes: > 0 })
                    {
                        long admittedPrefetch = HostEvaluatorBudget.LimitPrefetchBytes(prefetchBytes,
                            admission.ReservedHostBytes, admission.ReadAvailableHostBytes?.Invoke());
                        load.AdviseDonorPrefetch(admittedPrefetch, ct);
                    }
                    long measureStart = Stopwatch.GetTimestamp();
                    observation = await new SelectedTensorGraphBenchmark(new ProcessRunner()).MeasureAsync(
                        load, cmd, contract, attemptDirectory, environment, intentionalRepeat: forceFresh, ct);
                    selectedWallMs = Stopwatch.GetElapsedTime(measureStart).TotalMilliseconds;
                }
            }

            string logPath = Path.Combine(attemptDirectory, observation.ObservationId.ToString("N") + ".log");
            metrics = SelectedTensorGraphBenchmark.ReadOrdinaryPrecisionMetrics(logPath, observation.Trace);
            if (Config.Current.Hardware.RequireLazyComponentPlacement && !ConfirmsLazyComponentPlacement(logPath))
                throw new InvalidDataException("The selected loader did not confirm lazy placement for the configured component tensors.");
            var completed = await PrepareBenchmarkEvidenceAsync(quant, string.Empty, benchDir, logitsDir, domains,
                tokens, saveLogits: false, allowIndependentGpuTopology, corpusOverrides: null);
            if (evidence.IdentityHash != completed.IdentityHash)
                throw new InvalidDataException("Selected benchmark inputs changed during the measurement.");
            receipt = new GraphBenchmarkReceipt(contract, observation.ObservationId, layout, qualification?.Construction, composition, production);
            evidence.SelectedGraph = receipt.Bind(evidence, domain);
            evidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(evidence);
            if (!reused && controlKey is { } key && !_verifiedClassSamples.ContainsKey(key))
            {
                using var controlTrace = PipelineTrace.Begin("benchmark.selected-paired-control");
                if (pendingIdentity != null && pending == null)
                    await SelectedTensorGraphBenchmark.SavePendingControlAsync(attemptDirectory, pendingIdentity, observation, ct);
                if (pending != null)
                    AnsiConsole.WriteLine("Resuming the fresh ordinary control for a verified pending selected score.");
                BenchmarkResult? control = null;
                string? failure = null;
                try
                {
                    control = measureOrdinaryControl == null ? null : await measureOrdinaryControl(evidence,
                        requireExactPositions ? (contract, observation.Trace) : null, ct);
                }
                catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or
                    System.ComponentModel.Win32Exception or UnauthorizedAccessException or System.Text.Json.JsonException)
                {
                    failure = ex.GetType().Name;
                }
                PplMetrics? ordinary = control?.Perplexity.GetValueOrDefault(domain);
                bool passed = ordinary != null && control!.ModelSizeBytes == modelBytes && PairedMetricsAgree(metrics, ordinary);
                await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(attemptDirectory,
                    observation.ObservationId.ToString("N") + ".paired-control.json"), new
                {
                    Passed = passed,
                    Failure = failure,
                    RequireExactPositions = requireExactPositions,
                    WitnessRecipe = key.WitnessRecipe,
                    Evidence = evidence.IdentityHash,
                    Selected = metrics,
                    Ordinary = ordinary,
                    OrdinaryEvidence = control?.Evidence?.IdentityHash,
                }, ct);
                controlTrace?.SetOutcome(new { passed, key.WitnessRecipe });
                if (!passed)
                {
                    _suspendedCompositionClasses.TryAdd(key.Class, 0);
                    trace?.SetOutcome(new { reason = ordinary == null ? "ordinary-control-unavailable" : "ordinary-control-drift" });
                    return null;
                }
                _verifiedClassSamples.TryAdd(key, 0);
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or
            System.ComponentModel.Win32Exception or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            trace?.SetOutcome(new { reason = ex.GetType().Name });
            if (localMap) throw;
            AnsiConsole.WriteLine($"Selected scoring unavailable ({ex.GetType().Name}). Using ordinary construction.");
            return null;
        }

        var result = new BenchmarkResult
        {
            Evidence = evidence,
            ModelSizeBytes = checked((ulong)layout.SerializedBytes),
            Perplexity = new Dictionary<string, PplMetrics>(StringComparer.OrdinalIgnoreCase) { ["general"] = metrics },
            LlamaBench = new LlamaBenchMetrics { Ngl = observation.ActualOffloadLayers, Backend = "selected" },
            StageMilliseconds = new()
            {
                [reused ? "selected_graph_evidence_reuse" : resumedControl ? "selected_graph_resumed_control" :
                    "selected_graph_benchmark"] = clock.Elapsed.TotalMilliseconds
            },
        };
        using var publish = PipelineTrace.Begin("benchmark.selected-publish");
        store.RecordEvaluation(receipt.Contract, observation);
        if (localMap)
        {
            if (selectedWallMs.HasValue) result.StageMilliseconds!["selected_process_wall"] = selectedWallMs.Value;
            // Individual layer maps have no ordinary TensorCombo key. Keep the
            // sealed graph observation and its exact map outside the parent DB row.
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(benchDir, "map-observation.json"),
                new { source = localMapSource, receipt, result }, ct);
            return result;
        }
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(benchDir, ct);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(benchDir, GraphBenchmarkReceipt.FileName), receipt, ct);
        if (footprint != null)
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(benchDir, SourcePreservationResourceReceipt.FileName),
                SourcePreservationResourceReceipt.FromMeasurement(result, footprint), ct);
        await WriteMetricsJsonAsync(benchDir, result);
        await using var db = new MagicQuantContext();
        var identity = await GetOrCreateBenchmarkIdentityAsync(db, quant);
        await SaveBenchmarkToDbAsync(db, identity.AiModelHash, identity.TensorCombo, identity.ImatrixDefinitionId,
            result, string.Empty, reused || resumedControl ? [] : [new PendingBenchmarkRunTiming
            {
                Category = DomainToCategory("general"), Domain = "general",
                StartedUtc = DateTime.UtcNow - clock.Elapsed, CompletedUtc = DateTime.UtcNow, Succeeded = true,
            }]);
        trace?.SetOutcome(new { route = reused ? "selected-reuse" : resumedControl ? "selected-resumed-control" : "selected-fresh", recipe = load.RecipeSha256,
            serializedBytes = layout.SerializedBytes });
        return result;
    }

    internal static bool PairedMetricsAgree(PplMetrics selected, PplMetrics ordinary) =>
        selected.Kld is double selectedKld && double.IsFinite(selectedKld) && selectedKld >= 0 &&
        ordinary.Kld is double ordinaryKld && double.IsFinite(ordinaryKld) && ordinaryKld >= 0 &&
        Math.Abs(selectedKld - ordinaryKld) <= 0.000001 &&
        double.IsFinite(selected.Ppl) && selected.Ppl > 0 && double.IsFinite(ordinary.Ppl) && ordinary.Ppl > 0 &&
        Math.Abs(selected.Ppl - ordinary.Ppl) <= 0.00001;

    internal async Task<BenchmarkResult> VerifyStandaloneFinalistAsync(HybridQuant quant,
        string modelPath, string originalBenchDir, string logitsDir, BenchmarkEvidenceManifest original,
        CancellationToken ct, (StandaloneTensorIdentity Original, StandaloneTensorIdentity Rebuilt)? equivalentArtifacts = null,
        string? verifiedGraphRecipe = null, bool discoveryControl = false,
        (TensorGraphEvaluationContract Route, GraphPositionTrace Trace)? exactControl = null)
    {
        ct.ThrowIfCancellationRequested();
        string directory = Path.Combine(originalBenchDir,
            discoveryControl ? "discovery-paired-control" : "standalone-verification", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        var domains = original.Domains.Keys.ToArray();
        var corpora = domains.ToDictionary(domain => domain,
            domain => BenchmarkEvidenceService.ResolveCorpusPath(originalBenchDir, domain), StringComparer.Ordinal);
        var evidence = await PrepareBenchmarkEvidenceAsync(quant, modelPath, directory, logitsDir, domains,
            original.TokenTarget, saveLogits: false, original.AllowIndependentGpuTopology, corpora);
        if (!BenchmarkEvidenceService.IsCompatible(original, evidence, equivalentArtifacts, verifiedGraphRecipe))
            throw new InvalidDataException("The standalone finalist does not match its measured artifact and benchmark inputs.");

        var result = await RunAllBenchmarksTransientAsync(quant, modelPath, directory, original.TokenTarget,
            logitsDir, saveLogits: false, domains, requireKld: true, original.AllowIndependentGpuTopology,
            evidence, forceRebenchmark: true, corpora, exactControl: exactControl);
        ct.ThrowIfCancellationRequested();
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, "standalone-verification.json"),
            new
            {
                OriginalEvidence = original.IdentityHash,
                StandaloneEvidence = evidence.IdentityHash,
                Route = "fresh-ordinary",
                TensorEquivalence = equivalentArtifacts is { } pair ? pair.Rebuilt : null,
                VerifiedGraphRecipe = verifiedGraphRecipe,
            }, ct);
        return result;
    }

    private async Task<BenchmarkResult> RunAllBenchmarksTransientAsync(
        HybridQuant quantConfig,
        string modelPath,
        string benchDir,
        int tokenTarget,
        string? klLogitsDir,
        bool saveLogits,
        IReadOnlyCollection<string> requestedDomains,
        bool requireKld,
        bool allowIndependentGpuTopology,
        BenchmarkEvidenceManifest evidence,
        bool forceRebenchmark,
        IReadOnlyDictionary<string, string>? corpusOverrides,
        string? normalizedRecipeIdentity = null, int? fixedNgl = null,
        (TensorGraphEvaluationContract Route, GraphPositionTrace Trace)? exactControl = null)
    {
        var reused = forceRebenchmark ? null : await BenchmarkEvidenceService.TryReadCompatibleResultAsync(
            quantConfig, modelPath, benchDir, klLogitsDir, requestedDomains, tokenTarget,
            saveLogits, allowIndependentGpuTopology, MagicQuant.Runtime.RunCancellation.Token, corpusOverrides);
        if (reused != null) return reused;
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(benchDir, MagicQuant.Runtime.RunCancellation.Token);

        if (_currentPlan == null)
        {
            throw new InvalidOperationException(
                "No benchmark execution plan has been discovered yet. " +
                "You must call EnsureExecutionPlanAsync() with the pure Q8 model first.");
        }

        ulong modelSizeBytes = TryGetModelSize(modelPath);
        var gpuQueueClock = Stopwatch.StartNew();
        await using var slotLease = await AcquireBenchmarkSlotAsync(
            modelSizeBytes,
            allowIndependentGpuTopology);
        gpuQueueClock.Stop();
        var slot = slotLease.Slot;

        int initialNgl = fixedNgl ?? ResolveDynamicNglForModel(modelSizeBytes, slot);
        var runtimeNgl = new RuntimeNglState
        {
            CurrentNgl = initialNgl,
            LastSuccessfulNgl = initialNgl
        };
        AnsiConsole.MarkupLine(
            $"[grey]Dynamic NGL:[/] model={Markup.Escape(Path.GetFileName(modelPath))}, size={(modelSizeBytes / 1024d / 1024d / 1024d):F2} GB, probe={Markup.Escape(_currentPlanQuantizationKey)} {(_currentPlan.Q8ModelSizeBytes / 1024d / 1024d / 1024d):F2} GB/{_currentPlan.Q8StableNgl}, native={(_currentPlan.NativeModelSizeBytes / 1024d / 1024d / 1024d):F2} GB/{_currentPlan.NativeStableNgl}, slot={Markup.Escape(slot.DisplayName)}, chosen={initialNgl}");

        var result = new BenchmarkResult
        {
            Evidence = evidence,
            StageMilliseconds = new Dictionary<string, double> { ["gpu_queue_wait"] = gpuQueueClock.Elapsed.TotalMilliseconds },
            ModelSizeBytes = modelSizeBytes,
            LlamaBench = new LlamaBenchMetrics
            {
                LogPath = null,
                Backend = slot.UsesGpu ? "disabled" : "cpu-disabled",
                Ngl = runtimeNgl.CurrentNgl,
                Test = "disabled",
                Tps = 0
            }
        };

        var corporaRoot = Path.Combine(Path.GetDirectoryName(benchDir)!, "_ppl_corpora");
        Directory.CreateDirectory(corporaRoot);

        if (saveLogits && !string.IsNullOrEmpty(klLogitsDir))
            Directory.CreateDirectory(klLogitsDir);

        foreach (var domain in requestedDomains)
        {
            string corpusPath = BenchmarkEvidenceService.ResolveCorpusPath(benchDir, domain, corpusOverrides);

            AnsiConsole.MarkupLine(
                $"[yellow]Running transient Perplexity ({Markup.Escape(domain)})[/] [grey]({Markup.Escape(slot.DisplayName)}, ngl={runtimeNgl.CurrentNgl})[/]");

            var cancellation = RunCancellation.Token;
            string logFile = Path.Combine(benchDir, $"perplexity_{domain}.log");
            bool resumableReference = saveLogits && !forceRebenchmark && klLogitsDir != null &&
                Config.Current.Hardware.BenchmarkPacedReadLibrary != null;
            int referenceLayers = fixedNgl ?? runtimeNgl.CurrentNgl;
            if (resumableReference && await BenchmarkEvidenceService.CanResumeReferenceDomainAsync(
                    evidence.Domains[domain], klLogitsDir!, domain, logFile, referenceLayers, slot.DeviceIndices, cancellation))
            {
                result.Perplexity[domain] = BenchmarkLogParser.ParsePerplexity(logFile, allowMissingKld: true);
                AnsiConsole.MarkupLine($"[green]Reused verified native reference ({Markup.Escape(domain)}).[/]");
                continue;
            }

            var processClock = Stopwatch.StartNew();
            string? positionPrefix = exactControl != null ? Path.Combine(benchDir, $"paired-positions-{domain}") : null;
            var metrics = (exactControl?.Route.ActualOffloadLayers ?? fixedNgl) is int pinned
                ? await RunPplBenchmarkAsync(modelPath, benchDir, domain, corpusPath, pinned, slot, klLogitsDir,
                    saveLogits, positionPrefix)
                : await RunPplBenchmarkWithNglFallbackAsync(
                    modelPath: modelPath,
                    benchDir: benchDir,
                    domain: domain,
                    corpusPath: corpusPath,
                    slot: slot,
                    runtimeNgl: runtimeNgl,
                    klLogitsDir: klLogitsDir,
                    saveLogits: saveLogits);

            if (exactControl is { } paired)
            {
                var ct = MagicQuant.Runtime.RunCancellation.Token;
                string log = await File.ReadAllTextAsync(Path.Combine(benchDir, $"perplexity_{domain}.log"), ct);
                SelectedTensorGraphBenchmark.VerifyPlacement(log, paired.Route);
                var actualTrace = GraphPositionTrace.Read(await File.ReadAllBytesAsync(positionPrefix + ".0", ct));
                if (actualTrace != paired.Trace)
                    throw new InvalidDataException("The ordinary control differs from the selected positional record.");
            }

            if (fixedNgl is int expectedLayers && ReadActualPerplexityOffload(benchDir, domain) != expectedLayers)
                throw new InvalidOperationException("Qualified candidate log did not confirm the reference GPU layer count.");

            if (requireKld && !HasMeaningfulKld(metrics.Kld))
            {
                throw new InvalidOperationException(
                    $"Non-base transient benchmark produced invalid KLD for domain '{domain}'. " +
                    $"KLD must be finite and nonnegative. Parsed value: {(metrics.Kld.HasValue ? metrics.Kld.Value.ToString(CultureInfo.InvariantCulture) : "null")}");
            }

            result.StageMilliseconds[$"perplexity_{domain}_process_total"] = processClock.Elapsed.TotalMilliseconds;
            if (saveLogits && !string.IsNullOrWhiteSpace(klLogitsDir))
            {
                if (resumableReference)
                    await BenchmarkEvidenceService.ValidateExecutionInputsAsync(evidence, quantConfig, modelPath,
                        benchDir, klLogitsDir, requestedDomains, corpusOverrides, cancellation, normalizedRecipeIdentity);
                await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(evidence, klLogitsDir, domain,
                    cancellation, ReadActualPerplexityOffload(benchDir, domain), slot.DeviceIndices,
                    completedLog: resumableReference ? logFile : null);
            }
            result.Perplexity[domain] = metrics;
            result.LlamaBench.Ngl = runtimeNgl.LastSuccessfulNgl;
        }

        await BenchmarkEvidenceService.ValidateExecutionInputsAsync(evidence, quantConfig, modelPath,
            benchDir, klLogitsDir, requestedDomains, corpusOverrides, MagicQuant.Runtime.RunCancellation.Token, normalizedRecipeIdentity);
        if (!saveLogits && fixedNgl is int expectedNgl && await ResolveQualifiedReferenceOffloadAsync(
                evidence, klLogitsDir!, MagicQuant.Runtime.RunCancellation.Token) != expectedNgl)
            throw new InvalidOperationException("Qualified reference routing changed during measurement.");
        await WriteMetricsJsonAsync(benchDir, result);
        return result;
    }

    // ----------------------------------------------------------------
    // Database helpers
    // ----------------------------------------------------------------

    /// <summary>Prepared tensor-map learning needs an FK before measurement. This row carries
    /// no evidence or categories and therefore cannot be consumed as measured truth.</summary>
    internal async Task EnsureUnmeasuredBenchmarkIdentityAsync(HybridQuant quant, CancellationToken ct)
    {
        await using var db = new MagicQuantContext();
        var identity = await GetOrCreateBenchmarkIdentityAsync(db, quant, ct);
        await EnsureBenchmarkPlaceholderAsync(db,
            TensorGroupProfileService.RequireCurrentArchitectureFamilyId(), TensorGroupProfileService.RequireCurrentProfileId(),
            identity.AiModelHash.Id, identity.ImatrixDefinitionId, identity.TensorCombo.Id, ct);
    }


    private async Task<(AiModelHash AiModelHash, TensorCombo TensorCombo, int? ImatrixDefinitionId)> GetOrCreateBenchmarkIdentityAsync(
        MagicQuantContext db,
        HybridQuant quantConfig,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        var currentHashStr = Cache.CurrentModelId;
        if (string.IsNullOrWhiteSpace(currentHashStr))
            throw new InvalidOperationException("Cache.CurrentModelId is not set.");

        var aiModelHash = await db.AiModelHashes
            .FirstOrDefaultAsync(x => x.UniqueHash == currentHashStr, ct);

        if (aiModelHash == null)
        {
            aiModelHash = new AiModelHash { UniqueHash = currentHashStr };
            db.AiModelHashes.Add(aiModelHash);
            await db.SaveChangesAsync(ct);
        }

        if (Cache.CurrentArchitectureFamilyId != null)
        {
            uint scopedId = await ArchitectureFamilyService.ResolveScopedAiModelHashIdAsync(db, ct);
            aiModelHash = await db.AiModelHashes.FirstAsync(x => x.Id == scopedId, ct);
        }

        var tensorCombo = await GetOrCreateTensorComboAsync(db, quantConfig, ct);

        var imatrixDefinitionId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, aiModelHash.Id, createIfMissing: true, ct);
        return (aiModelHash, tensorCombo, imatrixDefinitionId);
    }

    private async Task<TensorCombo> GetOrCreateTensorComboAsync(
        MagicQuantContext db,
        HybridQuant quant,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        var c = (TensorConfig)quant;

        var existing = await db.TensorCombos.FirstOrDefaultAsync(x =>
            x.BaseQuant == c.BaseQuant &&
            x.Embeddings == c.Embeddings &&
            x.LmHead == c.LmHead &&
            x.AttnQ == c.AttnQ &&
            x.AttnKV == c.AttnKV &&
            x.AttnOutput == c.AttnOutput &&
            x.FfnUpGate == c.FfnUpGate &&
            x.FfnDown == c.FfnDown &&
            x.MoeExperts == c.MoeExperts &&
            x.MoeRouter == c.MoeRouter, ct);

        if (existing != null)
            return existing;

        var newCombo = new TensorCombo(c);
        db.TensorCombos.Add(newCombo);
        await db.SaveChangesAsync(ct);
        return newCombo;
    }

    internal static async Task<Guid> EnsureBenchmarkPlaceholderAsync(MagicQuantContext db,
        int architectureFamilyId, int tensorGroupProfileId, uint aiModelHashId, int? imatrixDefinitionId,
        Guid tensorComboId, CancellationToken ct)
    {
        using var trace = PipelineTrace.Begin("sqlite.benchmark-placeholder");
        // SQLite reserves the writer when this transaction begins. The lookup and
        // insert must be serialized with ordinary result persistence, then release
        // the writer before waiting for the GPU or running a benchmark.
        await using var transaction = await db.Database.BeginTransactionAsync(ct);
        var existing = await db.AiBenchmarks
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId && x.TensorGroupProfileId == tensorGroupProfileId &&
                x.AiModelHashId == aiModelHashId && x.ImatrixDefinitionId == imatrixDefinitionId && x.TensorComboId == tensorComboId)
            .Select(x => (Guid?)x.Id)
            .FirstOrDefaultAsync(ct);
        if (existing.HasValue)
        {
            await transaction.CommitAsync(ct);
            trace?.SetOutcome(new { cacheHit = true });
            return existing.Value;
        }

        var placeholder = new AiBenchmark
        {
            ArchitectureFamilyId = architectureFamilyId,
            TensorGroupProfileId = tensorGroupProfileId,
            AiModelHashId = aiModelHashId,
            ImatrixDefinitionId = imatrixDefinitionId,
            TensorComboId = tensorComboId
        };
        db.AiBenchmarks.Add(placeholder);
        await db.SaveChangesAsync(ct);
        await transaction.CommitAsync(ct);
        db.Entry(placeholder).State = EntityState.Detached;
        trace?.SetOutcome(new { cacheHit = false });
        return placeholder.Id;
    }

    private async Task SaveBenchmarkToDbAsync(
        MagicQuantContext db,
        AiModelHash model,
        TensorCombo combo,
        int? imatrixDefinitionId,
        BenchmarkResult res,
        string modelPath,
        IReadOnlyCollection<PendingBenchmarkRunTiming> executedRunTimings)
    {
        if (res.Evidence == null || !BenchmarkEvidenceService.HasValidArtifactIdentity(res.Evidence) ||
            res.Evidence.IdentityHash != BenchmarkEvidenceService.ComputeIdentityHash(res.Evidence))
            throw new InvalidOperationException("Refusing to persist benchmark metrics without a complete evidence identity.");
        using var transaction = await db.Database.BeginTransactionAsync();

        try
        {
            bool isBaseModel =
                combo.BaseQuant == BaselineQuants.NativeSourceUniqueId &&
                combo.Embeddings == 0 &&
                combo.LmHead == 0 &&
                combo.AttnQ == 0 &&
                combo.AttnKV == 0 &&
                combo.AttnOutput == 0 &&
                combo.FfnUpGate == 0 &&
                combo.FfnDown == 0 &&
                combo.MoeExperts == 0 &&
                combo.MoeRouter == 0;

            ulong sizeBytes =
                res.ModelSizeBytes.GetValueOrDefault() > 0
                    ? res.ModelSizeBytes!.Value
                    : (File.Exists(modelPath) ? (ulong)new FileInfo(modelPath).Length : 0UL);

            int architectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
            int tensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId();

            var bench = await db.AiBenchmarks
                .Include(x => x.CategorBenchmarks)
                .FirstOrDefaultAsync(x =>
                    x.ArchitectureFamilyId == architectureFamilyId &&
                    x.TensorGroupProfileId == tensorGroupProfileId &&
                    x.AiModelHashId == model.Id &&
                    x.ImatrixDefinitionId == imatrixDefinitionId &&
                    x.TensorComboId == combo.Id);

            if (bench == null)
            {
                bench = new AiBenchmark
                {
                    ArchitectureFamilyId = architectureFamilyId,
                    TensorGroupProfileId = tensorGroupProfileId,
                    AiModelHashId = model.Id,
                    ImatrixDefinitionId = imatrixDefinitionId,
                    TensorComboId = combo.Id
                };

                db.AiBenchmarks.Add(bench);
                await db.SaveChangesAsync();
            }

            if (bench.CategorBenchmarks.Count > 0 && bench.EvidenceIdentityHash != res.Evidence.IdentityHash)
                await BenchmarkEvidenceService.ArchiveDbEvidenceAsync(bench, MagicQuant.Runtime.RunCancellation.Token);

            if (!BenchmarkEvidenceService.HasValidMetrics(res, res.Perplexity.Keys, requireKld: res.Evidence.CompareLogits))
                throw new InvalidOperationException("Refusing to persist nonfinite, negative or incomplete benchmark metrics.");

            if (executedRunTimings.Count == 0 && bench.EvidenceIdentityHash == res.Evidence.IdentityHash &&
                bench.SizeBytes == sizeBytes && bench.TokensPerSecond == (res.LlamaBench?.Tps ?? 0) &&
                bench.Ngl == (byte)(res.LlamaBench?.Ngl ?? 0) &&
                bench.CategorBenchmarks.Count == res.Perplexity.Count &&
                res.Perplexity.All(pair => bench.CategorBenchmarks.Any(row =>
                    row.Category == DomainToCategory(pair.Key.ToLowerInvariant()) &&
                    row.Ppl == pair.Value.Ppl && row.PplError == pair.Value.PplError &&
                    row.Kld == (isBaseModel && !res.Evidence.CompareLogits ? 0d : pair.Value.Kld))))
            {
                await transaction.CommitAsync();
                return;
            }

            bench.TokensPerSecond = res.LlamaBench?.Tps ?? 0;
            bench.Ngl = (byte)(res.LlamaBench?.Ngl ?? 0);
            bench.EvidenceIdentityHash = res.Evidence.IdentityHash;

            if (sizeBytes > 0)
            {
                bench.SizeBytes = sizeBytes;
            }
            else if (bench.SizeBytes == 0)
            {
                bench.SizeBytes = 0;
            }

            await db.SaveChangesAsync();

            if (bench.CategorBenchmarks != null && bench.CategorBenchmarks.Count > 0)
            {
                db.Set<CategoryBenchmark>().RemoveRange(bench.CategorBenchmarks);
                await db.SaveChangesAsync();
            }

            var categories = new List<CategoryBenchmark>();

            foreach (var kvp in res.Perplexity)
            {
                string domain = kvp.Key.ToLowerInvariant();
                var m = kvp.Value;

                byte category = DomainToCategory(domain);

                double kld;
                if (isBaseModel && !res.Evidence.CompareLogits)
                {
                    kld = 0d;
                }
                else
                {
                    if (!HasMeaningfulKld(m.Kld))
                    {
                        throw new InvalidOperationException(
                            $"Refusing to save non-base benchmark with invalid KLD. Domain='{domain}', KLD='{m.Kld?.ToString(CultureInfo.InvariantCulture) ?? "null"}'");
                    }

                    kld = m.Kld!.Value;
                }

                categories.Add(new CategoryBenchmark
                {
                    AiBenchmarkId = bench.Id,
                    Category = category,
                    Ppl = m.Ppl,
                    PplError = m.PplError,
                    Kld = kld
                });
            }

            if (categories.Count > 0)
            {
                db.Set<CategoryBenchmark>().AddRange(categories);
                await db.SaveChangesAsync();
            }

            if (executedRunTimings.Count > 0)
            {
                var categoryIdLookup = await db.Set<CategoryBenchmark>()
                    .Where(x => x.AiBenchmarkId == bench.Id)
                    .ToDictionaryAsync(x => x.Category, x => x.Id);

                foreach (var timing in executedRunTimings)
                {
                    Guid? categoryBenchmarkId = null;
                    if (categoryIdLookup.TryGetValue(timing.Category, out var foundCategoryId))
                        categoryBenchmarkId = foundCategoryId;

                    db.BenchmarkRuns.Add(new BenchmarkRun
                    {
                        Id = Guid.NewGuid(),
                        ArchitectureFamilyId = architectureFamilyId,
                        TensorGroupProfileId = tensorGroupProfileId,
                        AiModelHashId = model.Id,
                        ImatrixDefinitionId = imatrixDefinitionId,
                        TensorComboId = combo.Id,
                        AiBenchmarkId = bench.Id,
                        CategoryBenchmarkId = categoryBenchmarkId,
                        Category = timing.Category,
                        StartedUtc = timing.StartedUtc,
                        CompletedUtc = timing.CompletedUtc,
                        DurationMs = Math.Max(0L, (long)(timing.CompletedUtc - timing.StartedUtc).TotalMilliseconds),
                        Succeeded = timing.Succeeded,
                        Error = timing.Error
                    });
                }

                await db.SaveChangesAsync();
            }

            await ReplaceBenchmarkLearnedSourcesAsync(db, bench, combo, architectureFamilyId, tensorGroupProfileId);

            bool fresh = executedRunTimings.Any(timing => timing.Succeeded);
            if (res.Evidence.CompareLogits)
                await CampaignBenchmarkCommits.RecordAsync(db, res.Evidence.IdentityHash, fresh, RunCancellation.Token);
            await transaction.CommitAsync();
            PipelineTrace.Event("benchmark.committed", new
            {
                identity = res.Evidence.IdentityHash, benchmarkId = bench.Id,
                selected = res.Evidence.SelectedGraph != null, candidate = res.Evidence.CompareLogits,
                fresh,
            });
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            await transaction.RollbackAsync();

            var inner = ex.InnerException?.Message;
            if (!string.IsNullOrWhiteSpace(inner))
            {
                AnsiConsole.MarkupLine($"[red]Failed to save benchmarks to DB:[/] {Markup.Escape(ex.Message)}");
                AnsiConsole.MarkupLine($"[red]Inner Exception:[/] {Markup.Escape(inner)}");
            }
            else
            {
                AnsiConsole.MarkupLine($"[red]Failed to save benchmarks to DB:[/] {Markup.Escape(ex.Message)}");
            }

            throw;
        }
    }


    private static async Task ReplaceBenchmarkLearnedSourcesAsync(
        MagicQuantContext db,
        AiBenchmark bench,
        TensorCombo combo,
        int architectureFamilyId,
        int tensorGroupProfileId)
    {
        await db.AiBenchmarkLearnedSources
            .Where(x => x.AiBenchmarkId == bench.Id)
            .ExecuteDeleteAsync();

        var groupSlots = new (byte GroupId, byte StoredValue)[]
        {
            (TReg.Embeddings.UniqueId, combo.Embeddings),
            (TReg.LmHead.UniqueId, combo.LmHead),
            (TReg.AttnQ.UniqueId, combo.AttnQ),
            (TReg.AttnKV.UniqueId, combo.AttnKV),
            (TReg.AttnOutput.UniqueId, combo.AttnOutput),
            (TReg.FfnUpGate.UniqueId, combo.FfnUpGate),
            (TReg.FfnDown.UniqueId, combo.FfnDown),
            (TReg.MoeExperts.UniqueId, combo.MoeExperts),
            (TReg.MoeRouter.UniqueId, combo.MoeRouter)
        };

        foreach (var (groupId, storedValue) in groupSlots)
        {
            if (storedValue == 0)
                continue;

            var runtimeBaselineId = BaselineQuants.DecodeTensorConfigGroupSlotToBaselineId(storedValue);
            if (runtimeBaselineId == BaselineQuants.BF16_Hybrid.UniqueId ||
                runtimeBaselineId == BaselineQuants.F16_Hybrid.UniqueId ||
                runtimeBaselineId == BaselineQuants.NativeSourceUniqueId)
                continue;

            var definition = await db.BaselineQuantDefinitions
                .AsNoTracking()
                .Where(x => (x.ArchitectureFamilyId == architectureFamilyId || x.ArchitectureFamilyId == null) &&
                            x.RuntimeBaselineId == runtimeBaselineId)
                .OrderByDescending(x => x.ArchitectureFamilyId.HasValue)
                .FirstOrDefaultAsync();

            if (definition == null)
                continue;

            db.AiBenchmarkLearnedSources.Add(new AiBenchmarkLearnedSource
            {
                Id = Guid.NewGuid(),
                AiBenchmarkId = bench.Id,
                ArchitectureFamilyId = architectureFamilyId,
                TensorGroupProfileId = tensorGroupProfileId,
                TensorComboId = combo.Id,
                TensorGroupId = groupId,
                BaselineQuantDefinitionId = definition.Id,
                SourceLearningBenchmarkId = null,
                BaselineCanonicalKey = definition.CanonicalKey,
                CreatedUtc = DateTime.UtcNow
            });
        }

        await db.SaveChangesAsync();
    }

    private static byte DomainToCategory(string domain)
    {
        return domain.Trim().ToLowerInvariant() switch
        {
            "general" => (byte)BenchmarkCategory.General,
            "math" => (byte)BenchmarkCategory.Math,
            "code" => (byte)BenchmarkCategory.Code,
            _ => throw new InvalidOperationException($"Unknown benchmark domain '{domain}'.")
        };
    }

    private async Task PersistFailedBenchmarkRunAsync(
        MagicQuantContext db,
        uint aiModelHashId,
        Guid tensorComboId,
        Guid aiBenchmarkId,
        int? imatrixDefinitionId,
        byte category,
        DateTime startedUtc,
        DateTime completedUtc,
        string error)
    {
        db.BenchmarkRuns.Add(new BenchmarkRun
        {
            Id = Guid.NewGuid(),
            ArchitectureFamilyId = TensorGroupProfileService.RequireCurrentArchitectureFamilyId(),
            TensorGroupProfileId = TensorGroupProfileService.RequireCurrentProfileId(),
            AiModelHashId = aiModelHashId,
            ImatrixDefinitionId = imatrixDefinitionId,
            TensorComboId = tensorComboId,
            AiBenchmarkId = aiBenchmarkId,
            CategoryBenchmarkId = null,
            Category = category,
            StartedUtc = startedUtc,
            CompletedUtc = completedUtc,
            DurationMs = Math.Max(0L, (long)(completedUtc - startedUtc).TotalMilliseconds),
            Succeeded = false,
            Error = error
        });

        await db.SaveChangesAsync();
    }

    private sealed class PendingBenchmarkRunTiming
    {
        public string Domain { get; set; } = string.Empty;
        public byte Category { get; set; }
        public DateTime StartedUtc { get; set; }
        public DateTime CompletedUtc { get; set; }
        public bool Succeeded { get; set; }
        public string? Error { get; set; }
    }

    // ----------------------------------------------------------------
    // Artifact reuse helpers
    // ----------------------------------------------------------------

    private Task WriteMetricsJsonAsync(string benchDir, BenchmarkResult result)
        => BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(benchDir, "bench_metrics.json"), result,
            MagicQuant.Runtime.RunCancellation.Token);

    private async Task<BenchmarkEvidenceManifest> PrepareBenchmarkEvidenceAsync(
        HybridQuant quant, string modelPath, string benchDir, string? logitsDir,
        IReadOnlyCollection<string> domains, int tokenTarget, bool saveLogits, bool allowIndependentGpuTopology,
        IReadOnlyDictionary<string, string>? corpusOverrides, string? qualifiedPayloadIdentity = null,
        string? normalizedRecipeIdentity = null)
    {
        string corpusRoot = Path.Combine(Path.GetDirectoryName(benchDir)!, "_ppl_corpora");
        Directory.CreateDirectory(corpusRoot);
        foreach (string domain in domains)
        {
            string corpus = BenchmarkEvidenceService.ResolveCorpusPath(benchDir, domain, corpusOverrides);
            if (corpusOverrides?.ContainsKey(domain) == true)
                await BenchmarkEvidenceService.HashFileAsync(corpus, MagicQuant.Runtime.RunCancellation.Token);
            else
                await PreparePplCorpusAsync(domain, corpus, tokenTarget);
        }
        return await BenchmarkEvidenceService.CreateAsync(quant, modelPath, benchDir, logitsDir, domains,
            tokenTarget, saveLogits, allowIndependentGpuTopology, MagicQuant.Runtime.RunCancellation.Token, corpusOverrides, qualifiedPayloadIdentity, normalizedRecipeIdentity);
    }

    private bool TryReadExistingLlamaBenchLog(string logPath, out LlamaBenchMetrics metrics)
    {
        metrics = null!;

        if (!File.Exists(logPath) || new FileInfo(logPath).Length == 0)
            return false;

        try
        {
            var parsed = BenchmarkLogParser.ParseLlamaBench(logPath);
            if (parsed.Tps.HasValue && parsed.Tps.Value > 0)
            {
                metrics = parsed;
                return true;
            }
        }
        catch
        {
            // ignore
        }

        return false;
    }

    private async Task<LlamaBenchMetrics> RunLlamaBenchAsync(
        string modelPath,
        string benchDir,
        int fixedNgl,
        BenchmarkSlot slot)
    {
        if (slot.UsesGpu)
            EnsureOffloadRequestWithinCap(fixedNgl, Config.Current.Hardware.BenchmarkMaxOffloadLayers);

        string logFile = Path.Combine(benchDir, "llamabench.md");

        var cmd = BenchmarkCommands.Bench(_bins.Bench, modelPath, slot.UsesGpu,
            fixedNgl, BuildTensorSplitArgs(slot, LlamaGpuTool.LlamaBench), lazyMode: Config.Current.Hardware.BenchmarkLazyMode);

        await RunFixedCommandWithRetryAsync(
            label: "llama-bench",
            cmd: cmd,
            logFile: logFile,
            slot: slot,
            attempts: 2,
            requirePplMarker: false);

        var parsed = BenchmarkLogParser.ParseLlamaBench(logFile);
        if (!parsed.Tps.HasValue || parsed.Tps.Value <= 0)
        {
            throw new InvalidOperationException(
                $"llama-bench completed but no valid TPS could be parsed from {logFile}");
        }

        return parsed;
    }

    private static int? ReadActualPerplexityOffload(string benchDir, string domain) =>
        BenchmarkLogParser.ReadActualOffloadLayers(File.ReadLines(Path.Combine(benchDir, $"perplexity_{domain}.log")));

    private async Task<PplMetrics> RunPplBenchmarkAsync(
        string modelPath,
        string benchDir,
        string domain,
        string corpusPath,
        int fixedNgl,
        BenchmarkSlot slot,
        string? klLogitsDir,
        bool saveLogits,
        string? positionPrefix = null)
    {
        int? cap = Config.Current.Hardware.BenchmarkMaxOffloadLayers;
        if (slot.UsesGpu)
            EnsureOffloadRequestWithinCap(fixedNgl, cap);

        string logFile = Path.Combine(benchDir, $"perplexity_{domain}.log");

        string? logitsPath = null;
        string? publishedLogitsPath = null;
        bool expectKld = false;

        if (!string.IsNullOrEmpty(klLogitsDir))
        {
            string logitsFile = Path.Combine(klLogitsDir, $"kld_logits_{domain}.bin");

            if (saveLogits)
            {
                publishedLogitsPath = logitsFile;
                logitsPath = Path.Combine(klLogitsDir, $".kld_logits_{domain}.{Guid.NewGuid():N}.partial");
                expectKld = false;
            }
            else if (File.Exists(logitsFile))
            {
                logitsPath = logitsFile;
                expectKld = true;
            }
        }

        var fixedRehearsal = Config.Current.QualifiedRehearsal is { UseFixedSingleGpuRoute: true } settings ? settings : null;
        int contextLength = fixedRehearsal?.FixedContextLength ?? 2048;
        bool requireLazyComponent = Config.Current.Hardware.RequireLazyComponentPlacement;
        bool confirmOffload = slot.UsesGpu && fixedNgl > 0 &&
            (cap != null || Config.Current.Hardware.BenchmarkFixedOffloadLayers != null || UsesMeasuredComponentOffloadLimit());
        var cmd = BenchmarkCommands.Perplexity(_bins.Ppl, modelPath, corpusPath, slot.UsesGpu,
            fixedNgl, BuildTensorSplitArgs(slot, LlamaGpuTool.CommonCli), logitsPath, expectKld, Config.Current.Hardware.BenchmarkLazyMode,
            maximumChunks: fixedRehearsal?.TokenTarget / contextLength,
            contextLength: contextLength, fixedRoute: fixedRehearsal != null,
            reportPlacement: requireLazyComponent || confirmOffload || positionPrefix != null);

        try
        {
            await RunFixedCommandWithRetryAsync(
                label: $"perplexity-{domain}",
                cmd: cmd,
                logFile: logFile,
                slot: slot,
                attempts: fixedRehearsal == null && positionPrefix == null ? 2 : 1,
                requirePplMarker: true, positionPrefix: positionPrefix);

            if (confirmOffload && BenchmarkLogParser.ReadActualOffloadLayers(File.ReadLines(logFile)) != fixedNgl)
                throw new InvalidDataException("The loader did not confirm the requested capped GPU offload route.");

            if (requireLazyComponent && !ConfirmsLazyComponentPlacement(logFile))
                throw new InvalidDataException("The loader did not confirm lazy reads for all configured component tensors.");

            bool allowMissingKld = !expectKld;
            var parsed = BenchmarkLogParser.ParsePerplexity(logFile, allowMissingKld);

            if (expectKld && !HasMeaningfulKld(parsed.Kld))
            {
                throw new InvalidOperationException(
                    $"Expected a real KLD for domain '{domain}', but parsed '{parsed.Kld?.ToString(CultureInfo.InvariantCulture) ?? "null"}' from {logFile}");
            }

            if (publishedLogitsPath != null)
            {
                var staged = new FileInfo(logitsPath!);
                if (!staged.Exists || staged.Length == 0)
                    throw new InvalidDataException("Native reference generation produced no logits.");
                // Rename the staged file over the local entry. In a rehearsal this
                // entry can be a link to a retained reference owned by another run.
                File.Move(staged.FullName, publishedLogitsPath, overwrite: true);
            }
            return parsed;
        }
        finally
        {
            if (publishedLogitsPath != null)
                File.Delete(logitsPath!);
        }
    }

    private async Task<PplMetrics> RunPplBenchmarkWithNglFallbackAsync(
        string modelPath,
        string benchDir,
        string domain,
        string corpusPath,
        BenchmarkSlot slot,
        RuntimeNglState runtimeNgl,
        string? klLogitsDir,
        bool saveLogits)
    {
        var fallbackNgls = BuildNglFallbackList(runtimeNgl.CurrentNgl);
        Exception? lastException = null;

        for (int i = 0; i < fallbackNgls.Count; i++)
        {
            int ngl = fallbackNgls[i];
            try
            {
                var metrics = await RunPplBenchmarkAsync(
                    modelPath: modelPath,
                    benchDir: benchDir,
                    domain: domain,
                    corpusPath: corpusPath,
                    fixedNgl: ngl,
                    slot: slot,
                    klLogitsDir: klLogitsDir,
                    saveLogits: saveLogits);

                runtimeNgl.CurrentNgl = ngl;
                runtimeNgl.LastSuccessfulNgl = ngl;
                return metrics;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                lastException = ex;
                string content = ex.ToString();
                bool retryable = LooksLikeRetryableGpuFailure(content);
                if (!retryable || i == fallbackNgls.Count - 1)
                    throw;

                int next = fallbackNgls[i + 1];
                AnsiConsole.MarkupLine(
                    $"[yellow]GPU failure at ngl={ngl} for model {Markup.Escape(Path.GetFileName(modelPath))}; retrying at ngl={next}.[/]");
            }
        }

        throw lastException ?? new InvalidOperationException("Perplexity benchmark failed after NGL fallbacks.");
    }

    private async Task RunFixedCommandWithRetryAsync(
        string label,
        NativeCommand cmd,
        string logFile,
        BenchmarkSlot slot,
        int attempts,
        bool requirePplMarker, string? positionPrefix = null)
    {
        var environment = slot.BuildProcessEnv();
        if (positionPrefix != null)
            environment = new Dictionary<string, string>(environment ?? new Dictionary<string, string>())
            {
                ["MQ_EVAL_POSITION_RECORD"] = positionPrefix,
            };

        CommandRunResult? last = null;

        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            last = await RunNativeCommandAsync(cmd, logFile, environment);

            string logContent = !string.IsNullOrWhiteSpace(last.LogOutput)
                ? last.LogOutput
                : (File.Exists(logFile) ? File.ReadAllText(logFile) : string.Empty);

            bool success = last.Success && logContent.Length >= 50;

            if (success && requirePplMarker)
            {
                success = LooksLikeSuccessfulPerplexityRun(logFile, logContent);
            }

            if (success)
                return;

            bool retryable = LooksLikeRetryableGpuFailure(logContent);

            if (attempt < attempts && retryable)
            {
                int retryNgl = ExtractNglFromCommand(cmd);
                AnsiConsole.MarkupLine(
                    $"[yellow]Transient benchmark failure detected at ngl={retryNgl} on slot {slot.SlotId} ({Markup.Escape(slot.DisplayName)}); retrying same NGL once before fallback.[/]");
                await Task.Delay(1500);
                continue;
            }

            throw new InvalidOperationException(
                $"{label} failed on fixed benchmark slot {slot.SlotId} ({Markup.Escape(slot.DisplayName)}).\n" +
                $"Command: {cmd}\n\nLog Output:\n{logContent}");
        }

        throw new InvalidOperationException(
            $"{label} failed after {attempts} attempts on slot {slot.SlotId} ({Markup.Escape(slot.DisplayName)}).\n" +
            $"{last?.LogOutput}");
    }

    private bool LooksLikeSuccessfulPerplexityRun(string logFile, string logContent)
    {
        if (string.IsNullOrWhiteSpace(logContent) || logContent.Length < 50)
            return false;

        try
        {
            var parsed = BenchmarkLogParser.ParsePerplexity(logFile, allowMissingKld: true);
            return parsed.Ppl > 0;
        }
        catch
        {
            return false;
        }
    }

    private static bool LooksLikeRetryableGpuFailure(string logContent)
    {
        if (string.IsNullOrWhiteSpace(logContent))
            return false;

        if (OomMarkers.Any(m => logContent.Contains(m, StringComparison.OrdinalIgnoreCase)))
            return true;

        if (logContent.Contains("failed to load model", StringComparison.OrdinalIgnoreCase))
            return true;

        if (logContent.Contains("error:", StringComparison.OrdinalIgnoreCase))
            return true;

        return false;
    }

    private static int ExtractNglFromCommand(NativeCommand cmd)
    {
        for (int i = 0; i < cmd.Arguments.Count - 1; i++)
            if (cmd.Arguments[i] == "-ngl" && int.TryParse(cmd.Arguments[i + 1], out int ngl)) return ngl;
        return 0;
    }

    // ----------------------------------------------------------------
    // Parsers
    // ----------------------------------------------------------------

    // ----------------------------------------------------------------
    // Corpus preparation
    // ----------------------------------------------------------------

    private async Task PreparePplCorpusAsync(string domain, string outPath, int tokenTarget)
    {
        if (tokenTarget <= 0)
            throw new ArgumentOutOfRangeException(nameof(tokenTarget), "Token target must be greater than zero.");

        if (IsPplCorpusUsable(outPath, tokenTarget))
            return;

        AnsiConsole.MarkupLine($"[grey]Generating corpus for domain: {domain}[/]");

        string pyScript = $@"
import sys
from datasets import load_dataset

domain = '{domain}'
out_path = r'{outPath}'
max_chars = {tokenTarget} * {PplCharsPerTokenEstimate}

def get_sources(d):
    if d == 'general': return [('{GeneralPplDatasetId}', 'wikitext-103-raw-v1', 'test', 'text'), ('{GeneralPplDatasetId}', 'wikitext-2-raw-v1', 'test', 'text')]
    if d == 'code': return [('codeparrot/codeparrot-clean', None, 'train', 'content')]
    if d == 'math': return [('{MathPplDatasetId}', 'main', 'test', 'question')]
    return []

parts = []
total = 0
source_errors = []
for ds, conf, split, field in get_sources(domain):
    try:
        load_args = {{'split': split, 'streaming': True}}
        d = load_dataset(ds, conf, **load_args) if conf else load_dataset(ds, **load_args)
        for row in d:
            text = row.get(field)
            if not text or not isinstance(text, str):
                continue
            chunk = text.strip() + '\n'
            parts.append(chunk)
            total += len(chunk)
            if total >= max_chars:
                break
    except Exception as e:
        message = f'Error loading {{ds}}: {{e}}'
        source_errors.append(message)
        print(message, file=sys.stderr)
    if total >= max_chars:
        break

if total < max_chars:
    details = '; '.join(source_errors) or 'dataset sources returned insufficient text'
    raise RuntimeError(
        f'Failed to build corpus for domain {{domain!r}}: collected '
        f'{{total}} of {{max_chars}} required characters. {{details}}'
    )

with open(out_path, 'w', encoding='utf-8') as f:
    f.write(''.join(parts))
";

        string scriptPath = Path.Combine(Path.GetDirectoryName(outPath)!, $"gen_{domain}.py");
        await File.WriteAllTextAsync(scriptPath, pyScript);

        await _pyManager.RunPipInstallAsync("datasets");
        var generationResult = await RunNativeCommandAsync(
            new NativeCommand(_pyManager.GetPythonExecutable(), [scriptPath]), null);

        if (!generationResult.Success)
        {
            throw new InvalidOperationException(
                $"Failed to generate perplexity corpus for domain '{domain}'.\n\n{generationResult.LogOutput}");
        }

        if (!IsPplCorpusUsable(outPath, tokenTarget))
        {
            throw new InvalidOperationException(
                $"Generated perplexity corpus for domain '{domain}' did not contain the required " +
                $"{(long)tokenTarget * PplCharsPerTokenEstimate:N0} characters: {outPath}");
        }
    }

    internal static bool IsPplCorpusUsable(string path, int tokenTarget)
    {
        if (tokenTarget <= 0 || !File.Exists(path))
            return false;

        try
        {
            long minimumCharacters = (long)tokenTarget * PplCharsPerTokenEstimate;
            using var reader = new StreamReader(path);
            var buffer = new char[4096];
            long totalCharacters = 0;

            while (totalCharacters < minimumCharacters)
            {
                int read = reader.Read(buffer, 0, buffer.Length);
                if (read == 0)
                    break;

                totalCharacters += read;
            }

            return totalCharacters >= minimumCharacters;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    // ----------------------------------------------------------------
    // Process / shell utilities
    // ----------------------------------------------------------------

    private sealed class CommandRunResult
    {
        public bool Success { get; init; }
        public int ExitCode { get; init; }
        public string LogOutput { get; init; } = string.Empty;
    }

    private async Task<CommandRunResult> RunNativeCommandAsync(
        NativeCommand cmd,
        string? logPath,
        IReadOnlyDictionary<string, string>? extraEnv = null)
    {
        var startInfo = BenchmarkCommands.CreateOrdinaryStartInfo(cmd, extraEnv);
        BenchmarkCommands.PinRocmDevice(startInfo, SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(Config.Current.Hardware));
        bool paced = BenchmarkCommands.ApplyPacedLoad(startInfo, Config.Current.Hardware);
        var result = await new MagicQuant.Runtime.ProcessRunner().RunAsync(startInfo, logPath);
        bool verified = !paced || result.CombinedOutput.Contains("paced-read: verified O_DIRECT", StringComparison.Ordinal);
        if (paced && result.Success && !verified)
            AnsiConsole.MarkupLine("[yellow]Benchmark did not verify paced O_DIRECT.[/]");
        return new CommandRunResult
        {
            Success = result.Success && verified,
            ExitCode = result.ExitCode,
            LogOutput = result.CombinedOutput
        };
    }

    private string GetRelativePath(string fullPath)
    {
        return Path.GetFileName(fullPath);
    }

    // ----------------------------------------------------------------
    // Internal plan / slot types
    // ----------------------------------------------------------------

    private sealed record BenchmarkExecutionPlan(
        string PlanModelPath,
        int StaticNgl,
        bool UsesGpu,
        int GroupSize,
        IReadOnlyList<BenchmarkSlot> Slots,
        int ProbeSchemaVersion = DynamicProbeSchemaVersion,
        ulong Q8ModelSizeBytes = 0,
        int Q8StableNgl = 0,
        ulong NativeModelSizeBytes = 0,
        int NativeStableNgl = 0,
        string NativeQuantizationKey = "",
        int MaxCandidateNgl = 0,
        string GpuMemoryLimitsJson = "{}",
        string TensorSplitJson = "{}",
        IReadOnlyList<BenchmarkSlot>? IndependentSlots = null,
        ulong IndependentMaxModelSizeBytes = 0,
        double SharedMeasuredJobsPerSecond = 0,
        double SharedMeasuredSecondsPerPass = 0,
        double IndependentMeasuredJobsPerSecond = 0,
        double IndependentMeasuredSecondsPerPass = 0,
        double? RecordedRam = null, string? ReferencePolicy = null)
    {
        public BenchmarkTopologyProfile SharedProfile => new(
            "shared",
            Slots,
            SharedMeasuredJobsPerSecond,
            SharedMeasuredSecondsPerPass);

        public BenchmarkTopologyProfile IndependentProfile => new(
            "independent",
            IndependentSlots ?? [],
            IndependentMeasuredJobsPerSecond,
            IndependentMeasuredSecondsPerPass);

        public string MeasurementFingerprint() => BenchmarkEvidenceService.HashJson(new
        {
            Version = 2,
            StaticNgl, UsesGpu, GroupSize, ProbeSchemaVersion, Q8ModelSizeBytes, Q8StableNgl,
            NativeModelSizeBytes, NativeStableNgl, NativeQuantizationKey, MaxCandidateNgl,
            GpuMemoryLimitsJson, TensorSplitJson, IndependentMaxModelSizeBytes,
            Shared = BenchmarkMeasurementTopology.Describe(SharedProfile),
            Independent = BenchmarkMeasurementTopology.Describe(IndependentProfile)
        });

        public static BenchmarkExecutionPlan CreateCpuPlan(string q8ModelPath)
            => new(
                PlanModelPath: q8ModelPath,
                StaticNgl: 0,
                UsesGpu: false,
                GroupSize: 0,
                Slots: new List<BenchmarkSlot> { new(0, Array.Empty<int>()) },
                ProbeSchemaVersion: DynamicProbeSchemaVersion,
                Q8ModelSizeBytes: 0,
                Q8StableNgl: 0,
                NativeModelSizeBytes: 0,
                NativeStableNgl: 0,
                NativeQuantizationKey: string.Empty,
                MaxCandidateNgl: 0,
                GpuMemoryLimitsJson: SerializeGpuMemoryLimits(),
                TensorSplitJson: "{}");
    }

    public sealed class RuntimeNglState
    {
        public int CurrentNgl { get; set; }
        public int LastSuccessfulNgl { get; set; }
    }

    private sealed record ExecutionPlanCacheKey(
        string HardwareFingerprint,
        string QuantizedModelFingerprint,
        string QuantizationKey,
        int DiscoveryTokenTarget,
        string PlanModelPath);
}
