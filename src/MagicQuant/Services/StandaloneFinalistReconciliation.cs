using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

/// <summary>Uses independent ordinary measurements to decide between provisional finalists and near ties.</summary>
internal static class StandaloneFinalistReconciliation
{
    public static async Task<IReadOnlyList<BenchmarkSnapshotRecord>> VerifyAsync(
        PredictionGuidedSelectionResult selection,
        Func<BenchmarkSnapshotRecord, CancellationToken, Task<BenchmarkResult>> measure,
        FinalRealBenchmarkEliminationService eliminator, string reportPath, CancellationToken ct)
    {
        var survivors = selection.Survivors;
        var tied = selection.Eliminations.Where(entry => survivors.Any(leader =>
            leader.CandidateIdentity == entry.Eliminator.CandidateIdentity &&
            Math.Abs(leader.Kld - entry.Eliminated.Kld) <= IsolationPruningConfig.FloatingPointEpsilon))
            .Select(entry => entry.Eliminated);
        var candidates = survivors.Concat(tied).DistinctBy(snapshot => snapshot.CandidateIdentity).ToArray();
        var measured = new List<BenchmarkSnapshotRecord>();
        var receipts = new List<object>();
        foreach (var candidate in candidates)
        {
            ct.ThrowIfCancellationRequested();
            var ordinary = await measure(candidate, ct);
            var samples = new List<BenchmarkResult> { ordinary };
            if (candidates.Any(other => other.CandidateIdentity != candidate.CandidateIdentity &&
                Math.Abs(other.Kld - candidate.Kld) <= IsolationPruningConfig.FloatingPointEpsilon))
                samples.Add(await measure(candidate, ct));

            var conservative = samples.OrderByDescending(sample => sample.Perplexity["general"].Kld).First();
            var general = conservative.Perplexity["general"];
            if (!MeasuredFrontierArchive.HasValidMetrics(candidate) || conservative.Evidence == null ||
                conservative.Evidence.SelectedGraph != null ||
                !BenchmarkEvidenceService.HasValidMetrics(conservative, ["general"], requireKld: true))
                throw new InvalidDataException($"Invalid standalone measurement for '{candidate.DisplayName}'.");

            measured.Add(new BenchmarkSnapshotRecord
            {
                Config = candidate.Config, Quant = candidate.Quant, DisplayName = candidate.DisplayName,
                ProviderName = candidate.ProviderName, BaselineFamily = candidate.BaselineFamily,
                IsHybrid = candidate.IsHybrid, IsExternalPureBaseline = candidate.IsExternalPureBaseline,
                IsExternalRebuiltBaseline = candidate.IsExternalRebuiltBaseline,
                IsMaterializedTensorMapped = candidate.IsMaterializedTensorMapped,
                EvidenceIdentityHash = candidate.EvidenceIdentityHash,
                NormalizedRecipeIdentity = candidate.NormalizedRecipeIdentity,
                ExternalRepositoryUrl = candidate.ExternalRepositoryUrl,
                SizeBytes = conservative.ModelSizeBytes!.Value, Kld = general.Kld!.Value, Ppl = general.Ppl,
            });
            receipts.Add(new
            {
                Candidate = candidate.CandidateIdentity, ProvisionalEvidence = candidate.EvidenceIdentityHash,
                ProvisionalSize = candidate.SizeBytes, ProvisionalKld = candidate.Kld,
                Samples = samples.Select(sample => new
                {
                    Evidence = sample.Evidence?.IdentityHash, Artifact = sample.Evidence?.ModelSha256,
                    sample.ModelSizeBytes, sample.Perplexity["general"].Kld, sample.Perplexity["general"].Ppl,
                }),
            });
        }

        var frontier = eliminator.Eliminate(measured).Survivors;
        var final = MeasuredSurvivorSpacing.Apply(frontier, [], eliminator,
            Config.SelectionMinimumNeighborGapFractionOfGlobalSpan);
        await BenchmarkEvidenceService.AtomicWriteAsync(reportPath,
            new { Version = 1, Observations = receipts, Frontier = frontier.Select(s => s.CandidateIdentity),
                Final = final.Select(s => s.CandidateIdentity) }, ct);
        return final;
    }
}
