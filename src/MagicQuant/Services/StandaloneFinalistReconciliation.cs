using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

/// <summary>Uses independent ordinary measurements to decide between provisional finalists and near ties.</summary>
internal static class StandaloneFinalistReconciliation
{
    internal const string ReportFileName = "magicquant.standalone-frontier.json";

    internal static bool IsEnabled => Config.Current.Discovery.VerifyStandaloneFinalists ||
        Config.Current.Source.CalibratedDenseGraph || Config.Current.Source.SelectedGraphQualificationPath != null;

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
        var initial = survivors.Concat(tied).DistinctBy(snapshot => snapshot.CandidateIdentity).ToArray();
        var pending = new Queue<BenchmarkSnapshotRecord>(initial);
        var scheduled = initial.Select(snapshot => snapshot.CandidateIdentity).ToHashSet();
        var measured = new List<BenchmarkSnapshotRecord>();
        var receipts = new List<object>();
        while (pending.TryDequeue(out var candidate))
        {
            ct.ThrowIfCancellationRequested();
            if (!MeasuredFrontierArchive.HasValidMetrics(candidate))
                throw new InvalidDataException($"Invalid provisional measurement for '{candidate.DisplayName}'.");
            var ordinary = await measure(candidate, ct);
            ValidateOrdinary(ordinary, candidate.DisplayName);
            var samples = new List<BenchmarkResult> { ordinary };
            double ordinaryKld = ordinary.Perplexity["general"].Kld!.Value;
            if (Math.Abs(ordinaryKld - candidate.Kld) > IsolationPruningConfig.FloatingPointEpsilon ||
                initial.Any(other => other.CandidateIdentity != candidate.CandidateIdentity &&
                    Math.Abs(other.Kld - candidate.Kld) <= IsolationPruningConfig.FloatingPointEpsilon))
            {
                var repeat = await measure(candidate, ct);
                ValidateOrdinary(repeat, candidate.DisplayName);
                if (repeat.ModelSizeBytes != ordinary.ModelSizeBytes ||
                    repeat.Evidence!.ModelSha256 != ordinary.Evidence!.ModelSha256)
                    throw new InvalidDataException($"Standalone repeats changed artifact identity for '{candidate.DisplayName}'.");
                samples.Add(repeat);
            }

            var conservative = samples.OrderByDescending(sample => sample.Perplexity["general"].Kld).First();
            var general = conservative.Perplexity["general"];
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

            // Reconsider a previously dominated candidate when fresh ordinary scores
            // remove its measured dominator. Never promote its provisional score.
            foreach (var entry in selection.Eliminations.Where(entry =>
                entry.Eliminator.CandidateIdentity == candidate.CandidateIdentity &&
                entry.Eliminator.SizeBytes <= entry.Eliminated.SizeBytes &&
                entry.Eliminator.Kld + IsolationPruningConfig.FloatingPointEpsilon < entry.Eliminated.Kld))
            {
                var displaced = entry.Eliminated;
                if (!scheduled.Contains(displaced.CandidateIdentity) &&
                    eliminator.Eliminate(measured.Append(displaced).ToArray()).Survivors.Any(
                        snapshot => snapshot.CandidateIdentity == displaced.CandidateIdentity))
                {
                    scheduled.Add(displaced.CandidateIdentity);
                    pending.Enqueue(displaced);
                }
            }
        }

        var frontier = eliminator.Eliminate(measured).Survivors;
        var final = MeasuredSurvivorSpacing.Apply(frontier, [], eliminator,
            Config.SelectionMinimumNeighborGapFractionOfGlobalSpan);
        await BenchmarkEvidenceService.AtomicWriteAsync(reportPath,
            new { Version = 1, Observations = receipts, Frontier = frontier.Select(s => s.CandidateIdentity),
                Final = final.Select(s => s.CandidateIdentity) }, ct);
        return final;
    }

    private static void ValidateOrdinary(BenchmarkResult measurement, string candidate)
    {
        if (measurement.Evidence == null || measurement.Evidence.SelectedGraph != null ||
            !BenchmarkEvidenceService.HasValidMetrics(measurement, ["general"], requireKld: true))
            throw new InvalidDataException($"Invalid standalone measurement for '{candidate}'.");
    }

}
