using System.Globalization;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB;
using MQ.DB.Models;
using Spectre.Console;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace MagicQuant.Configuration;

/// <summary>
/// Loads one YAML document, applies supported CLI overrides, and initializes runtime state.
/// Custom files inherit typed defaults, not values from the distributed YAML profile.
/// </summary>
public static class MagicQuantYamlLoader
{
    public sealed record LoadedConfiguration(string Path, MagicQuantYamlConfig Settings, IReadOnlyList<string> Warnings);

    public static MagicQuantYamlConfig LoadAndApply(string commandName, IReadOnlyList<CliArg> args)
    {
        var loaded = Read(args);
        Apply(loaded);
        return loaded.Settings;
    }

    /// <summary>Reads and validates configuration without changing globals or creating directories.</summary>
    public static LoadedConfiguration Read(IReadOnlyList<CliArg> args)
    {
        string configPath = ResolveConfigPath(args);
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"MagicQuant config file was not found at '{configPath}'. Pass --config or copy config.default.yaml next to the executable.");
        string yaml = File.ReadAllText(configPath);
        var warnings = YamlConfigurationDiagnostics.Inspect(yaml);
        if (warnings.Count > 0 && args.Any(a => string.Equals(a.Name, "strict-config", StringComparison.OrdinalIgnoreCase)))
            throw new InvalidOperationException(string.Join(Environment.NewLine, warnings));
        var deserializer = new DeserializerBuilder()
            .IgnoreUnmatchedProperties()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .Build();
        var config = deserializer.Deserialize<MagicQuantYamlConfig>(yaml) ?? MagicQuantYamlConfig.CreateDefault();
        ConfigurationShapeValidator.Validate(config);
        ApplyCliOverrides(config, args);
        ConfigurationShapeValidator.Validate(config);
        if (config.Hardware.ScratchCapacityMultiplier < 1m)
            throw new InvalidOperationException("hardware.scratch_capacity_multiplier must be at least 1.0.");
        if (config.Hardware.SelectedHostPressureTargetPercent is < 1 or > 99)
            throw new InvalidDataException("hardware.selected_host_pressure_target_percent must be 1–99.");
        if (config.Hardware.SelectedDonorPrefetchMib < 0)
            throw new InvalidOperationException("hardware.selected_donor_prefetch_mib must be nonnegative.");
        BaselineQuants.ValidateCandidateMaxBitRange(config.Discovery.CandidateMaxBitRange);
        BaselineQuants.ResolveDiscoveryAnchor(config.Discovery.AnchorBitRange, config.Discovery.AnchorBaseline, config.Flags.UseImatrix);
        if (string.Equals(config.Baselines.StandardBaselinesMode?.Trim(), "selected", StringComparison.OrdinalIgnoreCase))
        {
            var unsupportedCarriers = (config.Baselines.EnabledStandardCombinationCarriers ?? [])
                .Where(name => !string.IsNullOrWhiteSpace(name))
                .Select(name => BaselineQuants.ResolveBuiltInStandardRoleBaseline(name.Trim()))
                .OfType<BaselineQuants>()
                .Where(baseline => !baseline.IsCombinationCarrierCandidate)
                .Select(baseline => baseline.Names[0])
                .Distinct()
                .ToArray();
            if (unsupportedCarriers.Length > 0)
                warnings = warnings.Append(
                    $"baselines.enabled_standard_combination_carriers: {string.Join(", ", unsupportedCarriers)} cannot act as built-in combination carriers. The list only filters existing carrier roles.").ToArray();
        }
        return new LoadedConfiguration(configPath, config, warnings);
    }

    public static void Apply(LoadedConfiguration loaded)
    {
        Cache.ActiveConfigPath = loaded.Path;
        NormalizeAndApply(loaded.Settings);
        Config.Load(loaded.Settings);
        AnsiConsole.MarkupLine($"[grey]Using config:[/] {Markup.Escape(loaded.Path)}");
        foreach (string warning in loaded.Warnings)
            AnsiConsole.MarkupLine($"[yellow]{Markup.Escape(warning)}[/]");
    }

    public static string ResolveConfigPath(IReadOnlyList<CliArg> args)
    {
        string? explicitPath = args.FirstOrDefault(a => string.Equals(a.Name, "config", StringComparison.OrdinalIgnoreCase))?.Value;
        if (!string.IsNullOrWhiteSpace(explicitPath))
            return Path.GetFullPath(explicitPath);

        return Path.Combine(AppContext.BaseDirectory, "config.default.yaml");
    }

    private static void NormalizeAndApply(MagicQuantYamlConfig config)
    {
        config.Paths.MagicQuantRoot = ResolveMagicQuantRoot(config.Paths.MagicQuantRoot);
        Cache.MagicQuantDirectory = config.Paths.MagicQuantRoot;
        Cache.LlamaRoot = NormalizeNullOrFullPath(config.Paths.LlamaRoot);
        Cache.LlamaBin = NormalizeNullOrFullPath(config.Paths.LlamaBin);
        Cache.ConvertScript = NormalizeNullOrFullPath(config.Paths.ConvertScript);
        Cache.ScratchRoots = NormalizeScratchRoots(config.Paths.ScratchRoots);

        Directory.CreateDirectory(Cache.MagicQuantDirectory!);

        config.Learning ??= new RuntimeLearningConfig();

        Cache.UseImatrix = config.Flags.UseImatrix;
        Cache.ForceImatrixRebuild = config.Flags.ForceImatrixRebuild;
        Cache.ForceRefreshHardwareProbe = config.Flags.ForceRefreshHardwareProbe;
        Cache.ConfirmTensorGroupProfile = config.Learning.ConfirmTensorGroupProfile;
        Cache.RebucketLearnedTensorGroupsFromExistingTruth = config.Learning.RebucketLearnedTensorGroupsFromExistingTruth;

        config.Hardware.GpuMemoryLimitsGb ??= new Dictionary<int, double>();
        config.Hardware.GpuMemoryLimitsGb = config.Hardware.GpuMemoryLimitsGb
            .Where(x => x.Key >= 0 && x.Value > 0d)
            .ToDictionary(x => x.Key, x => x.Value);

        Cache.GpuMemoryLimitsGb = config.Hardware.GpuMemoryLimitsGb
            .Where(x => x.Key >= 0 && x.Value > 0d)
            .ToDictionary(x => x.Key, x => x.Value);

        RuntimeSearchSpace.AllowHighPrecisionHybrids = config.Flags.AllowHighPrecisionHybrids;
        Cache.CurrentArchitectureFamilyName =
            config.Identity.ArchitectureFamilyName?.Trim() ?? string.Empty;

        Cache.AllowArchitectureFamilyAliasOverride =
            config.Identity.AllowArchitectureFamilyAliasOverride;

        Cache.CurrentArchitectureFamilyId = null;
        Cache.CurrentTensorGroupProfileId = null;
        Cache.CurrentTensorGroupProfileFingerprintHash = null;

        config.Output.OutputDir = string.IsNullOrWhiteSpace(config.Output.OutputDir)
            ? null
            : config.Output.OutputDir.Trim();

        config.Output.OutputNamePrefix = string.IsNullOrWhiteSpace(config.Output.OutputNamePrefix)
            ? "Model"
            : config.Output.OutputNamePrefix.Trim();

        config.Readme ??= new RuntimeReadmeConfig();

        config.Readme.TitleModelNameOverride = string.IsNullOrWhiteSpace(config.Readme.TitleModelNameOverride)
            ? null
            : config.Readme.TitleModelNameOverride.Trim();

        config.Readme.Frontmatter ??= new Dictionary<string, object?>(StringComparer.OrdinalIgnoreCase);
        config.Readme.Frontmatter = config.Readme.Frontmatter
            .Where(x => !string.IsNullOrWhiteSpace(x.Key) && !IsEmptyFrontmatterValue(x.Value))
            .ToDictionary(x => x.Key.Trim(), x => x.Value, StringComparer.OrdinalIgnoreCase);

        if (config.Prediction.BitStressThresholdCandidates.Count == 0)
            config.Prediction.BitStressThresholdCandidates.Add(config.Prediction.DefaultBitStressThreshold);

        config.Prediction.BitStressThresholdCandidates = config.Prediction.BitStressThresholdCandidates
            .Where(x => x > 0d)
            .Distinct()
            .OrderBy(x => x)
            .ToList();

        if (config.Prediction.MinimumFitRows < 2)
            config.Prediction.MinimumFitRows = 2;

        if (config.CandidateSelection.InteriorWindowFractions.Count == 0)
        {
            config.CandidateSelection.InteriorWindowFractions.Add(0.35d);
            config.CandidateSelection.InteriorWindowFractions.Add(0.35d);
        }

        config.CandidateSelection.InteriorWindowFractions = config.CandidateSelection.InteriorWindowFractions
            .Select(x => Math.Clamp(x, 0d, 1d))
            .Where(x => x > 0d)
            .ToList();

        config.CandidateSelection.MaxCandidatesPerInteriorWindow = Math.Max(1, config.CandidateSelection.MaxCandidatesPerInteriorWindow);
        config.CandidateSelection.MaxFallbackAttemptsPerAnchor = Math.Max(1, config.CandidateSelection.MaxFallbackAttemptsPerAnchor);
        config.CandidateSelection.NearBaselineMaxSizeGrowthPercent = Math.Max(0d, config.CandidateSelection.NearBaselineMaxSizeGrowthPercent);
        config.CandidateSelection.MinimumKldImprovementEpsilon = Math.Max(0d, config.CandidateSelection.MinimumKldImprovementEpsilon);
        if (config.CandidateSelection.ConditionalDiscoveryMaxNewRequests is int requestLimit)
            config.CandidateSelection.ConditionalDiscoveryMaxNewRequests = Math.Clamp(requestLimit, 0, 160);
        config.CandidateSelection.AdaptiveRestorationMaxSingles = Math.Clamp(config.CandidateSelection.AdaptiveRestorationMaxSingles, 0, 16);
        config.CandidateSelection.AdaptiveRestorationMaxPairs = Math.Clamp(config.CandidateSelection.AdaptiveRestorationMaxPairs, 0, 16);
        config.CandidateSelection.DiversityScanMultiplier = Math.Max(1, config.CandidateSelection.DiversityScanMultiplier);
        config.CandidateSelection.DiversityScanMinCandidates = Math.Max(1, config.CandidateSelection.DiversityScanMinCandidates);
        config.CandidateSelection.DiversityScanMaxCandidates = Math.Max(config.CandidateSelection.DiversityScanMinCandidates, config.CandidateSelection.DiversityScanMaxCandidates);

        config.IsolationPruning.KldSizeRescueMaxCandidatesPerGroup = Math.Clamp(config.IsolationPruning.KldSizeRescueMaxCandidatesPerGroup, 0, 16);
        config.IsolationPruning.KldSizeRescueMaxContextProbesPerRun = Math.Clamp(config.IsolationPruning.KldSizeRescueMaxContextProbesPerRun, 0, 128);

        config.AnomalyDetection ??= new RuntimeAnomalyDetectionConfig();
        config.SynergyDetection ??= new RuntimeSynergyDetectionConfig();
        NormalizeSynergyDetection(config);
        config.AnomalyDetection.MaxAnomalyRefinementRounds = Math.Clamp(config.AnomalyDetection.MaxAnomalyRefinementRounds, 0, 1);
        config.AnomalyDetection.MinActualGainVsTwinKld = Math.Max(0d, config.AnomalyDetection.MinActualGainVsTwinKld);
        config.AnomalyDetection.MinPredictedSizeSavingsVsTwinPercent = Math.Max(0d, config.AnomalyDetection.MinPredictedSizeSavingsVsTwinPercent);
        config.AnomalyDetection.MaxProbeGroupCount = Math.Clamp(config.AnomalyDetection.MaxProbeGroupCount, 1, 9);
        config.AnomalyDetection.MaxProbesPerSeed = Math.Max(1, config.AnomalyDetection.MaxProbesPerSeed);
        config.AnomalyDetection.MaxTotalProbesPerRun = Math.Max(0, config.AnomalyDetection.MaxTotalProbesPerRun);
        config.AnomalyDetection.MaxPredictionSpaceGapVsTwinKld = Math.Max(0d, config.AnomalyDetection.MaxPredictionSpaceGapVsTwinKld);
        config.AnomalyDetection.MaxRelativePredictionPenaltyVsTwin = Math.Clamp(config.AnomalyDetection.MaxRelativePredictionPenaltyVsTwin, 0d, 1d);
        config.AnomalyDetection.PredictionSpaceViolationMargin = Math.Max(0d, config.AnomalyDetection.PredictionSpaceViolationMargin);
        config.AnomalyDetection.AnomalyAdjustmentShrinkFactor = Math.Clamp(config.AnomalyDetection.AnomalyAdjustmentShrinkFactor, 0d, 1d);
        config.AnomalyDetection.MinRuleConfidenceToApply = Math.Clamp(config.AnomalyDetection.MinRuleConfidenceToApply, 0d, 1d);
        config.AnomalyDetection.MaxNegativeAdjustmentKld = Math.Max(0d, config.AnomalyDetection.MaxNegativeAdjustmentKld);
        config.AnomalyDetection.MaxPositiveAdjustmentKld = Math.Max(0d, config.AnomalyDetection.MaxPositiveAdjustmentKld);
        config.AnomalyDetection.MaxAdjustmentFractionOfBaseKld = Math.Clamp(config.AnomalyDetection.MaxAdjustmentFractionOfBaseKld, 0d, 1d);
        config.AnomalyDetection.MaxConfirmedPairwiseOrderingAdjustmentKld = Math.Max(0d, config.AnomalyDetection.MaxConfirmedPairwiseOrderingAdjustmentKld);
        config.AnomalyDetection.MaxSmokeCandidatesPerReferenceZone = Math.Max(1, config.AnomalyDetection.MaxSmokeCandidatesPerReferenceZone);

        foreach (var repository in config.Baselines.CustomRepositories)
        {
            repository.RepoId = repository.RepoId.Trim();
            repository.Revision = string.IsNullOrWhiteSpace(repository.Revision)
                ? null
                : repository.Revision.Trim();
        }

        ApplyStandardBaselineFilters(config.Baselines);
        BaselineQuants.ResetDynamicCustomBaselines();
    }


    private static void NormalizeSynergyDetection(MagicQuantYamlConfig config)
    {
        var s = config.SynergyDetection;
        s.MaxRefinementRounds = Math.Clamp(s.MaxRefinementRounds, 0, 1);
        s.ExactContextConfidenceMultiplier = Math.Clamp(s.ExactContextConfidenceMultiplier, 0d, 1d);
        s.SameSelectedGroupsConfidenceMultiplier = Math.Clamp(s.SameSelectedGroupsConfidenceMultiplier, 0d, 1d);
        s.EquivalentQuantFamilyConfidenceMultiplier = Math.Clamp(s.EquivalentQuantFamilyConfidenceMultiplier, 0d, 1d);
        s.GroupFamilySuspicionConfidenceMultiplier = Math.Clamp(s.GroupFamilySuspicionConfidenceMultiplier, 0d, 1d);
        s.MinConfidenceToApplyAdjustment = Math.Clamp(s.MinConfidenceToApplyAdjustment, 0d, 1d);
        s.MinConfidenceToScheduleTransferProbe = Math.Clamp(s.MinConfidenceToScheduleTransferProbe, 0d, 1d);
        s.MaxNegativeAdjustmentKld = Math.Max(0d, s.MaxNegativeAdjustmentKld);
        s.MaxNegativeAdjustmentFractionOfBaseKld = Math.Clamp(s.MaxNegativeAdjustmentFractionOfBaseKld, 0d, 1d);
        s.MaxTransferProbesPerTemplate = Math.Max(0, s.MaxTransferProbesPerTemplate);
        s.MaxTotalTransferProbesPerRun = Math.Max(0, s.MaxTotalTransferProbesPerRun);
        s.TransferProbeContextStrata ??= new RuntimeSynergyTransferProbeContextStrataConfig();
        s.TransferProbeContextStrata.HighFidelityReferenceQuants ??= new List<string>();
        s.TransferProbeContextStrata.MidFidelityReferenceQuants ??= new List<string>();
        s.TransferProbeContextStrata.LowFidelityReferenceQuants ??= new List<string>();
        s.MaxExploratoryContextPairsPerRun = Math.Max(0, s.MaxExploratoryContextPairsPerRun);
        s.ExploratoryPairBitRanges ??= new List<int>();
        s.ExploratoryPairBitRanges = s.ExploratoryPairBitRanges.Where(x => x is >= 1 and <= 16).Distinct().OrderBy(x => x).ToList();
        s.ExploratoryPairContextStrata ??= new List<string>();
        s.ExploratoryPairContextStrata = s.ExploratoryPairContextStrata
            .Where(x => !string.IsNullOrWhiteSpace(x))
            .Select(x => x.Trim().ToLowerInvariant())
            .Distinct(StringComparer.Ordinal)
            .ToList();
        s.MaxNonRuleGroupContextMismatches = Math.Clamp(s.MaxNonRuleGroupContextMismatches, 0, 9);
        s.MinSmokeScore = Math.Clamp(s.MinSmokeScore, 0d, 1d);
        s.MaxSmokeGapKld = Math.Max(0d, s.MaxSmokeGapKld);
        s.TopRejectedSmokePreview = Math.Max(1, s.TopRejectedSmokePreview);
        s.MaxTemplateCompositionGroupCount = Math.Clamp(s.MaxTemplateCompositionGroupCount, 1, 9);
        s.MaxCompositionProbesPerRun = Math.Max(0, s.MaxCompositionProbesPerRun);
        s.MaxTemplatesToCompose = Math.Max(0, s.MaxTemplatesToCompose);
        s.MinTemplateConfidenceForComposition = Math.Clamp(s.MinTemplateConfidenceForComposition, 0d, 1d);
        s.MinCombinedExpectedSizeSavingsPercent = Math.Max(0d, s.MinCombinedExpectedSizeSavingsPercent);
        s.MinFailureMarginForContaminationKld = Math.Max(0d, s.MinFailureMarginForContaminationKld);
        s.ContaminationPenaltyConfidenceMultiplier = Math.Clamp(s.ContaminationPenaltyConfidenceMultiplier, 0d, 1d);
    }

    private static void ApplyStandardBaselineFilters(RuntimeBaselineConfig baselineConfig)
    {
        string mode = (baselineConfig.StandardBaselinesMode ?? "all").Trim().ToLowerInvariant();

        HashSet<byte>? learning = null;
        HashSet<byte>? carriers = null;
        HashSet<byte>? explicitCandidates = null;

        if (mode == "none")
        {
            learning = new HashSet<byte>();
            carriers = new HashSet<byte>();
            explicitCandidates = new HashSet<byte>();
        }
        else if (mode == "selected")
        {
            learning = ResolveStandardBaselineIds(baselineConfig.EnabledStandardLearningBaselines);
            carriers = ResolveStandardBaselineIds(baselineConfig.EnabledStandardCombinationCarriers);
            explicitCandidates = ResolveStandardBaselineIds(baselineConfig.EnabledStandardExplicitGroupCandidates);
        }

        BaselineQuants.ConfigureStandardRoleFilters(learning, carriers, explicitCandidates);
    }

    private static HashSet<byte> ResolveStandardBaselineIds(IEnumerable<string> names)
    {
        var result = new HashSet<byte>();

        foreach (var raw in names ?? Array.Empty<string>())
        {
            if (string.IsNullOrWhiteSpace(raw))
                continue;

            var baseline = BaselineQuants.ResolveBuiltInStandardRoleBaseline(raw.Trim());
            if (baseline == null)
            {
                throw new InvalidOperationException(
                    $"Unknown built-in baseline '{raw}'. " +
                    $"Known values: {string.Join(", ", BaselineQuants.GetBuiltInStandardBaselines().Select(x => x.Names[0]))}");
            }

            result.Add(baseline.UniqueId);
        }

        return result;
    }


    private static void ApplyCliOverrides(MagicQuantYamlConfig config, IReadOnlyList<CliArg> args)
    {
        config.Learning ??= new RuntimeLearningConfig();

        string? Get(string name) => args.FirstOrDefault(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase))?.Value;
        bool Has(string name) => args.Any(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase));

        config.Paths.MagicQuantRoot = Prefer(Get("magic-quant-root"), config.Paths.MagicQuantRoot);
        config.Paths.ModelDir = Prefer(Get("model-dir"), config.Paths.ModelDir);
        config.Paths.LlamaRoot = Prefer(Get("llama-root"), config.Paths.LlamaRoot);
        config.Paths.LlamaRuntime = Prefer(Get("llama-runtime"), config.Paths.LlamaRuntime);
        config.Paths.LlamaBin = Prefer(Get("llama-bin"), config.Paths.LlamaBin);
        config.Paths.ConvertScript = Prefer(Get("convert-script"), config.Paths.ConvertScript);

        config.Discovery ??= new RuntimeDiscoveryConfig();
        config.Source ??= new RuntimeSourceConfig();
        config.Source.GgufPath = NormalizeNullOrFullPath(Prefer(Get("source-gguf"), config.Source.GgufPath));
        config.Source.TensorInventoryDirectory = NormalizeNullOrFullPath(config.Source.TensorInventoryDirectory);
        config.Hardware.SelectedGpuConcurrencyReceiptPath = NormalizeNullOrFullPath(config.Hardware.SelectedGpuConcurrencyReceiptPath);
        config.Source.SelectedGraphQualificationPath = NormalizeNullOrFullPath(config.Source.SelectedGraphQualificationPath);
        config.Source.SelectedGraphClassQualificationPath = NormalizeNullOrFullPath(config.Source.SelectedGraphClassQualificationPath);
        if (Get("anchor-bit-range") is string anchorBitRange)
            config.Discovery.AnchorBitRange = int.TryParse(anchorBitRange, out int family)
                ? family
                : throw new InvalidOperationException("--anchor-bit-range must be an integer.");
        if (Get("candidate-max-bit-range") is string maxBitRange)
            config.Discovery.CandidateMaxBitRange = int.TryParse(maxBitRange, out int maximum)
                ? maximum
                : throw new InvalidOperationException("--candidate-max-bit-range must be an integer.");
        config.Discovery.AnchorBaseline = Prefer(Get("anchor-baseline"), config.Discovery.AnchorBaseline);
        if (Get("freeze-formats") is string formats)
            config.Source.FreezeFormats = formats.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList();

        if (Has("use-imatrix")) config.Flags.UseImatrix = true;
        if (Has("imatrix-force-rebuild")) config.Flags.ForceImatrixRebuild = true;
        if (Has("relearn-baseline-mappings") || Has("force-relearn-baseline-tensor-mappings"))
            throw new InvalidOperationException("--relearn-baseline-mappings was removed because it globally wiped learned tensor truth. Use YAML learning.force_relearn_architecture_family, learning.force_relearn_standard_baselines, or custom_repositories/includes/force_relearn instead.");
        if (Has("recheck-hardware-probe") || Has("force-refresh-hardware-probe") || Has("force_refresh_hardware_probe")) config.Flags.ForceRefreshHardwareProbe = true;
        if (Has("no-original-group-candidates")) config.Flags.OriginalGroupCandidates = false;
        if (Has("allow-high-precision-hybrids")) config.Flags.AllowHighPrecisionHybrids = true;
        if (Has("rebucket-learned-tensor-groups") || Has("rebucket-tensor-groups-from-db") || Has("relearn-tensor-groups-from-db"))
        {
            // Kept as a harmless compatibility alias. Rebucket is now enabled by default
            // because it is the safe/idempotent path after regex profile changes.
            config.Learning.RebucketLearnedTensorGroupsFromExistingTruth = true;
        }
        if (Has("no-rebucket-learned-tensor-groups") || Has("disable-tensor-group-rebucket") || Has("full-relearn-tensor-groups"))
            config.Learning.RebucketLearnedTensorGroupsFromExistingTruth = false;
        if (Has("skip-tensor-group-confirm") || Has("yes-tensor-groups"))
            config.Learning.ConfirmTensorGroupProfile = false;

        config.Imatrix.ImatrixUrl = Prefer(Get("imatrix-url"), config.Imatrix.ImatrixUrl);
        config.Imatrix.DatasetRepo = Prefer(Get("imatrix-dataset-repo"), config.Imatrix.DatasetRepo);
        config.Imatrix.DatasetSplit = Prefer(Get("imatrix-dataset-split"), config.Imatrix.DatasetSplit);
        config.Imatrix.DatasetConfig = Prefer(Get("imatrix-dataset-config"), config.Imatrix.DatasetConfig);
        config.Imatrix.DatasetLocalFile = Prefer(Get("imatrix-dataset-local-file"), config.Imatrix.DatasetLocalFile);

        if (ulong.TryParse(Get("manual-max-predicted-size-bytes"), out var manualBytes))
            config.Prediction.ManualMaxPredictedSizeBytes = manualBytes;

        if (TryParseFiniteDouble(Get("prediction-default-bit-stress-threshold"), out var defaultBitStress) && defaultBitStress > 0d)
            config.Prediction.DefaultBitStressThreshold = defaultBitStress;

        if (int.TryParse(Get("prediction-minimum-fit-rows"), out var minFitRows) && minFitRows >= 2)
            config.Prediction.MinimumFitRows = minFitRows;

        var bitStressCandidates = ParseDoubleList(Get("prediction-bit-stress-threshold-candidates"));
        if (bitStressCandidates.Count > 0)
            config.Prediction.BitStressThresholdCandidates = bitStressCandidates;

        if (TryParseFiniteDouble(Get("selection-near-baseline-max-size-growth-percent"), out var nearPct) && nearPct >= 0d)
            config.CandidateSelection.NearBaselineMaxSizeGrowthPercent = nearPct;

        var windows = ParseDoubleList(Get("selection-interior-window-fractions"));
        if (windows.Count > 0)
            config.CandidateSelection.InteriorWindowFractions = windows;

        if (int.TryParse(Get("selection-max-candidates-per-interior-window"), out var maxInterior) && maxInterior > 0)
            config.CandidateSelection.MaxCandidatesPerInteriorWindow = maxInterior;

        if (int.TryParse(Get("selection-max-fallback-attempts-per-anchor"), out var maxFallbacks) && maxFallbacks > 0)
            config.CandidateSelection.MaxFallbackAttemptsPerAnchor = maxFallbacks;

        if (TryParseFiniteDouble(Get("selection-minimum-kld-improvement-epsilon"), out var minKldEpsilon) && minKldEpsilon >= 0d)
            config.CandidateSelection.MinimumKldImprovementEpsilon = minKldEpsilon;

        if (TryParseFiniteDouble(Get("selection-minimum-neighbor-gap-fraction"), out var neighborGap) && neighborGap >= 0d)
            config.CandidateSelection.MinimumNeighborGapFractionOfGlobalSpan = neighborGap;

        if (TryParseFiniteDouble(Get("selection-near-lower-anchor-brutal-zone-fraction"), out var brutalZone) && brutalZone >= 0d)
            config.CandidateSelection.NearLowerAnchorBrutalZoneFractionOfPairSpan = brutalZone;

        if (TryParseFiniteDouble(Get("selection-near-anchor-required-kld-gain-fraction"), out var brutalGain) && brutalGain >= 0d)
            config.CandidateSelection.NearAnchorRequiredKldGainFractionOfPairGap = brutalGain;

        if (Has("allow-eight-bit-anchor-replacements"))
            config.CandidateSelection.AllowEightBitAnchorReplacements = true;

        if (Has("validate-all-anomaly-strict-candidates-after-success"))
            config.CandidateSelection.ValidateAllAnomalyStrictCandidatesAfterSuccess = true;

        if (TryParseBool(Get("selection-diversify-validation-candidates"), out var diversifyValidationCandidates))
            config.CandidateSelection.DiversifyValidationCandidates = diversifyValidationCandidates;

        if (int.TryParse(Get("selection-diversity-scan-multiplier"), out var diversityScanMultiplier) && diversityScanMultiplier > 0)
            config.CandidateSelection.DiversityScanMultiplier = diversityScanMultiplier;

        if (int.TryParse(Get("selection-diversity-scan-min-candidates"), out var diversityScanMinCandidates) && diversityScanMinCandidates > 0)
            config.CandidateSelection.DiversityScanMinCandidates = diversityScanMinCandidates;

        if (int.TryParse(Get("selection-diversity-scan-max-candidates"), out var diversityScanMaxCandidates) && diversityScanMaxCandidates > 0)
            config.CandidateSelection.DiversityScanMaxCandidates = diversityScanMaxCandidates;

        if (TryParseBool(Get("selection-diversity-low-bit-only"), out var diversityLowBitOnly))
            config.CandidateSelection.DiversityLowBitOnly = diversityLowBitOnly;

        config.Output.OutputDir = Prefer(Get("output-dir"), config.Output.OutputDir);
        config.Output.OutputNamePrefix = Prefer(Get("output-name-prefix"), config.Output.OutputNamePrefix) ?? "Model";
        if (Has("export-external-learned-baselines")) config.Output.ExportExternalLearnedBaselines = true;
        if (Has("reuse-existing-final-artifacts")) config.Output.ReuseExistingFinalArtifacts = true;

        config.Identity.ArchitectureFamilyName = Prefer(Get("architecture-family"), config.Identity.ArchitectureFamilyName);
        if (Has("allow-architecture-family-alias-override")) config.Identity.AllowArchitectureFamilyAliasOverride = true;
    }

    private static bool TryParseFiniteDouble(string? value, out double result)
    {
        result = 0;
        if (value == null) return false;
        if (!double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out result) || !double.IsFinite(result))
            throw new ArgumentException($"Invalid numeric option value '{value}'. Use a finite number with a decimal point.");
        return true;
    }

    private static bool TryParseBool(string? value, out bool result)
    {
        result = false;
        if (string.IsNullOrWhiteSpace(value))
            return false;

        var normalized = value.Trim();
        if (bool.TryParse(normalized, out result))
            return true;

        if (string.Equals(normalized, "1", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "yes", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "y", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "on", StringComparison.OrdinalIgnoreCase))
        {
            result = true;
            return true;
        }

        if (string.Equals(normalized, "0", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "no", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "n", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "off", StringComparison.OrdinalIgnoreCase))
        {
            result = false;
            return true;
        }

        return false;
    }

    private static List<double> ParseDoubleList(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return new List<double>();

        return value
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(x => TryParseFiniteDouble(x, out var parsed) ? (double?)parsed : null)
            .Where(x => x.HasValue)
            .Select(x => x!.Value)
            .ToList();
    }

    private static string? Prefer(string? preferred, string? fallback)
        => string.IsNullOrWhiteSpace(preferred) ? fallback : preferred;

    private static bool IsEmptyFrontmatterValue(object? value)
    {
        if (value == null)
            return true;

        if (value is string text)
            return string.IsNullOrWhiteSpace(text);

        if (value is System.Collections.IEnumerable sequence && value is not string)
        {
            foreach (var item in sequence)
            {
                if (!IsEmptyFrontmatterValue(item))
                    return false;
            }

            return true;
        }

        return false;
    }

    private static string ResolveMagicQuantRoot(string? configured)
    {
        if (!string.IsNullOrWhiteSpace(configured))
            return Path.GetFullPath(configured);

        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), MagicConstants.MagicQuantFolder);
    }


    private static List<string> NormalizeScratchRoots(IEnumerable<string>? roots)
    {
        if (roots == null)
            return new List<string>();

        return roots
            .Where(x => !string.IsNullOrWhiteSpace(x))
            .Select(x => Path.GetFullPath(x.Trim()))
            .Distinct(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal)
            .ToList();
    }
    private static string? NormalizeNullOrFullPath(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return null;

        return Path.GetFullPath(value);
    }
}
