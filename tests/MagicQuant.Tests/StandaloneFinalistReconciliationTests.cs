using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class StandaloneFinalistReconciliationTests
{
    [Fact]
    public async Task Fresh_measurements_can_replace_provisional_survivor_with_verified_near_tie()
    {
        static BenchmarkSnapshotRecord Snapshot(BaselineQuants baseline, double score, ulong size)
        {
            var quant = HybridQuant.CreatePureBaseline(baseline);
            return new() { Quant = quant, Config = (TensorConfig)quant, Kld = score, Ppl = 3, SizeBytes = size };
        }

        var provisional = Snapshot(BaselineQuants.Q8_0, .01, 20);
        var challenger = Snapshot(BaselineQuants.Q4_K_M, .01, 21);
        var selection = new PredictionGuidedSelectionResult
        {
            Survivors = [provisional],
            Eliminations = [new() { Eliminator = provisional, Eliminated = challenger }],
        };
        var count = new Dictionary<BenchmarkSnapshotRecord, int>();
        string report = Path.Combine(Path.GetTempPath(), $"mq-finalists-{Guid.NewGuid():N}.json");
        try
        {
            var result = await StandaloneFinalistReconciliation.VerifyAsync(selection, (snapshot, _) =>
            {
                count[snapshot] = count.GetValueOrDefault(snapshot) + 1;
                return Task.FromResult(new BenchmarkResult
                {
                    Evidence = new(),
                    ModelSizeBytes = snapshot.SizeBytes,
                    Perplexity = new() { ["general"] = new() { Ppl = 3, Kld = snapshot == challenger ? .008 : .012 } },
                });
            }, new FinalRealBenchmarkEliminationService(), report, default);
            Assert.Equal(2, result.Count);
            Assert.Equal(challenger.CandidateIdentity, result[0].CandidateIdentity);
            Assert.All(count.Values, times => Assert.Equal(2, times));
            Assert.True(File.Exists(report));
        }
        finally
        {
            File.Delete(report);
        }
    }
}
