using MagicQuant.Configuration;
using MagicQuant.Runtime;
using Spectre.Console;

namespace MagicQuant.Services;

internal static class DiscoveryDevelopment
{
    internal static void Validate(RuntimeDiscoveryConfig options)
    {
        if (options.Incremental is { } stages && (stages.MaxNewRequests is < 0 || stages.MinimumBytes < 0 ||
            !double.IsFinite(stages.MinimumGain) || stages.MinimumGain < 0 || options.ForceFreshCandidateScores ||
            options.LocalSubdivision != null || options.DiagnoseStandaloneFinalists))
            throw new ArgumentException("Incremental discovery requires nonnegative thresholds and compatible evidence reuse.");
        if (options.StopAfter is not (null or "isolation" or "pruning" or "archive" or
            "prediction" or "anomaly" or "selection"))
            throw new ArgumentException("Unknown discovery.stop_after stage.");
        if (options.ResumeMeasuredFrontierSha256 != null &&
            (options.ResumeIsolation || options.StopAfter is not (null or "selection")))
            throw new ArgumentException("A restored selection skips earlier stages.");
        if (options.ForceFreshCandidateScores && (options.ResumeIsolation || options.DeduplicateValidationMaps))
            throw new ArgumentException("Forced fresh scores conflict with explicit measurement reuse.");
        if (options.LocalSubdivision is not { } local) return;
        if (options.StopAfter != "selection" || local.LayersPerBand < 1 ||
            local.MaxProposals is <= 0 || local.StopAfterFlatBands is <= 0 ||
            string.IsNullOrWhiteSpace(local.Group) || local.ParentEvidence == local.DonorEvidence ||
            !Digest(local.ParentEvidence) || !Digest(local.DonorEvidence))
            throw new ArgumentException("Local subdivision requires a selection stop, distinct evidence IDs, group and positive band settings.");
        static bool Digest(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);
    }

    internal static bool Stop(string stage)
    {
        if (Config.Current.Discovery.StopAfter != stage) return false;
        PipelineTrace.Event("discovery.development-stop", new { stage });
        AnsiConsole.WriteLine($"Development stop after {stage}. No export. Remove or advance discovery.stop_after to continue.");
        return true;
    }
}
