using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal static class StandaloneFinalistReconciliation
{
    internal const string ReportFileName = "magicquant.standalone-diagnostic.json";

    internal static async Task<IReadOnlyList<BenchmarkSnapshotRecord>> ForApprovalAsync(
        PredictionGuidedSelectionResult selection, Configuration.MagicQuantYamlConfig config,
        Func<BenchmarkSnapshotRecord, CancellationToken, Task<BenchmarkResult>> measure,
        string reportPath, CancellationToken ct)
    {
        var survivors = selection.Survivors;
        if (survivors.Any(x => x.IsNativeReference))
            survivors = survivors.Where(x => !x.IsNativeReference).ToArray();
        if (survivors.Count == 0 || !config.Discovery.DiagnoseStandaloneFinalists)
            return survivors;

        // A diagnostic can report a difference. It has no authority to re-rank the frontier.
        var observations = new List<object>();
        foreach (var candidate in survivors.DistinctBy(s => s.CandidateIdentity))
        {
            ct.ThrowIfCancellationRequested();
            var sample = await measure(candidate, ct);
            if (sample.Evidence == null || sample.Evidence.SelectedGraph != null ||
                !BenchmarkEvidenceService.HasValidMetrics(sample, ["general"], requireKld: true))
                throw new InvalidDataException($"Invalid standalone diagnostic for '{candidate.DisplayName}'.");
            observations.Add(new
            {
                candidate.CandidateIdentity, candidate.EvidenceIdentityHash, candidate.Kld,
                DiagnosticEvidence = sample.Evidence.IdentityHash, sample.Evidence.ModelSha256,
                sample.ModelSizeBytes, DiagnosticKld = sample.Perplexity["general"].Kld,
            });
        }
        await BenchmarkEvidenceService.AtomicWriteAsync(reportPath, new { Version = 1, observations }, ct);
        return survivors;
    }
}
