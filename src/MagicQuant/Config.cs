using MagicQuant.Configuration;
using MQ.DB.Models;

namespace MagicQuant;

/// <summary>
/// Process-wide normalized settings for one CLI run. Load through MagicQuantYamlLoader;
/// tests changing this state must restore the previous configuration.
/// </summary>
public static class Config
{
    public static MagicQuantYamlConfig Current { get; private set; } = MagicQuantYamlConfig.CreateDefault();

    public static void Load(MagicQuantYamlConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        BaselineQuants.ConfigureDiscoveryAnchor(config.Discovery.AnchorBitRange, config.Discovery.AnchorBaseline, config.Flags.UseImatrix,
            config.Discovery.CandidateMaxBitRange);
        OneBitSearch.Configure(config.Discovery.DisableOneBitSearch);
        if (OneBitSearch.Blocks(BaselineQuants.DiscoveryAnchor.UniqueId))
            throw new InvalidOperationException("A one-bit anchor conflicts with discovery.disable_one_bit_search.");
        Current = config;
    }

    public static void SetResolvedCustomBaselines(IEnumerable<ResolvedCustomBaselineSpec> baselines)
    {
        Current.Baselines.ResolvedCustomBaselines = baselines?.ToList() ?? new List<ResolvedCustomBaselineSpec>();
    }

    public static ResolvedCustomBaselineSpec? GetResolvedCustomBaseline(string canonicalKey)
    {
        return Current.Baselines.ResolvedCustomBaselines.FirstOrDefault(x =>
            string.Equals(x.CanonicalKey, canonicalKey, StringComparison.Ordinal));
    }

    public static string[] FreezeFormats => (Current.Source.FreezeFormats ?? [])
        .Select(format => format.Trim().ToUpperInvariant())
        .Distinct(StringComparer.Ordinal)
        .OrderBy(format => format, StringComparer.Ordinal)
        .ToArray();

    public static string[] FreezeTensorNames => (Current.Source.FreezeTensorNames ?? [])
        .Distinct(StringComparer.Ordinal)
        .OrderBy(name => name, StringComparer.Ordinal)
        .ToArray();

    internal static string[] ExactSourceComponentTensorNames =>
        Current.Discovery.ExactSourceComponentTensorNames is { } names
            ? names.OrderBy(name => name, StringComparer.Ordinal).ToArray()
            : FreezeTensorNames;

    public static bool HasSourcePreservation => FreezeFormats.Length > 0 || FreezeTensorNames.Length > 0;

    public static ulong ManualMaxPredictedSizeBytes => Current.Prediction.ManualMaxPredictedSizeBytes;

    public static IReadOnlyList<double> PredictionBitStressThresholdCandidates =>
        Current.Prediction.BitStressThresholdCandidates.Count == 0
            ? new[] { Current.Prediction.DefaultBitStressThreshold }
            : Current.Prediction.BitStressThresholdCandidates;

    public static double PredictionDefaultBitStressThreshold => Current.Prediction.DefaultBitStressThreshold;
    public static int PredictionMinimumFitRows => Math.Max(2, Current.Prediction.MinimumFitRows);
    public static long MaxInMemoryCombinationLoadRows => Math.Max(1L, Current.Prediction.MaxInMemoryCombinationLoadRows);

    public static double SelectionNearBaselineMaxSizeGrowthPercent =>
        Math.Max(0d, Current.CandidateSelection.NearBaselineMaxSizeGrowthPercent);

    public static IReadOnlyList<double> SelectionInteriorWindowFractions =>
        Current.CandidateSelection.InteriorWindowFractions.Count == 0
            ? new[] { 0.35d, 0.35d }
            : Current.CandidateSelection.InteriorWindowFractions;

    public static int SelectionMaxCandidatesPerInteriorWindow =>
        Math.Max(1, Current.CandidateSelection.MaxCandidatesPerInteriorWindow);

    public static bool SelectionCompleteInteriorCoverage => Current.CandidateSelection.CompleteInteriorCoverage;

    public static int SelectionMaxFallbackAttemptsPerAnchor =>
        Math.Max(1, Current.CandidateSelection.MaxFallbackAttemptsPerAnchor);

    public static bool SelectionSmartFallbackEnabled =>
        Current.CandidateSelection.SmartFallbackEnabled && SelectionSmartFallbackAttemptsPerFailure > 0;

    public static int SelectionSmartFallbackAttemptsPerFailure =>
        Math.Max(0, Current.CandidateSelection.SmartFallbackAttemptsPerFailure);

    public static int SelectionSmartFallbackMaxHigherFidelitySteps =>
        Math.Max(0, Current.CandidateSelection.SmartFallbackMaxHigherFidelitySteps);

    public static double SelectionMinimumKldImprovementEpsilon =>
        Math.Max(0d, Current.CandidateSelection.MinimumKldImprovementEpsilon);

    public static double SelectionMinimumNeighborGapFractionOfGlobalSpan =>
        Math.Clamp(Current.CandidateSelection.MinimumNeighborGapFractionOfGlobalSpan, 0d, 1d);

    public static double SelectionNearLowerAnchorBrutalZoneFractionOfPairSpan =>
        Math.Clamp(Current.CandidateSelection.NearLowerAnchorBrutalZoneFractionOfPairSpan, 0d, 1d);

    public static double SelectionNearAnchorRequiredKldGainFractionOfPairGap =>
        Math.Max(0d, Current.CandidateSelection.NearAnchorRequiredKldGainFractionOfPairGap);

    public static bool SelectionAllowEightBitAnchorReplacements =>
        Current.CandidateSelection.AllowEightBitAnchorReplacements;

    public static bool SelectionValidateAllAnomalyStrictCandidatesAfterSuccess =>
        Current.CandidateSelection.ValidateAllAnomalyStrictCandidatesAfterSuccess;

    public static bool SelectionDiversifyValidationCandidates =>
        Current.CandidateSelection.DiversifyValidationCandidates;

    public static int SelectionDiversityScanMultiplier =>
        Math.Max(1, Current.CandidateSelection.DiversityScanMultiplier);

    public static int SelectionDiversityScanMinCandidates =>
        Math.Max(1, Current.CandidateSelection.DiversityScanMinCandidates);

    public static int SelectionDiversityScanMaxCandidates =>
        Math.Max(SelectionDiversityScanMinCandidates, Current.CandidateSelection.DiversityScanMaxCandidates);

    public static bool SelectionDiversityLowBitOnly =>
        Current.CandidateSelection.DiversityLowBitOnly;

    public static RuntimeAnomalyDetectionConfig AnomalyDetection => Current.AnomalyDetection;
    public static RuntimeSynergyDetectionConfig SynergyDetection => Current.SynergyDetection;
    public static bool AnomalyDetectionEnabled => Current.AnomalyDetection.Enabled;
    public static bool SynergyDetectionEnabled => Current.SynergyDetection.Enabled;

    public static string? OutputDirectory => Current.Output.OutputDir;
    public static string OutputNamePrefix => string.IsNullOrWhiteSpace(Current.Output.OutputNamePrefix)
        ? "Model"
        : Current.Output.OutputNamePrefix.Trim();

    public static bool ExportExternalLearnedBaselines => Current.Output.ExportExternalLearnedBaselines;
    public static bool AttemptMmprojBuild => Current.Output.AttemptMmprojBuild;
    public static bool RequireMmprojForVisionModels => Current.Output.RequireMmprojForVisionModels;
    public static bool ReuseExistingFinalArtifacts => Current.Output.ReuseExistingFinalArtifacts;

}
