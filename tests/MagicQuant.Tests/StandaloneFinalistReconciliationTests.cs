using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class StandaloneFinalistReconciliationTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Invalid_or_mismatched_repeat_cannot_be_hidden_by_a_valid_higher_score(bool invalidMetric)
    {
        var quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0);
        var candidate = new BenchmarkSnapshotRecord { Quant = quant, Config = (TensorConfig)quant, Kld = .01, Ppl = 3, SizeBytes = 20 };
        string report = Path.Combine(Path.GetTempPath(), $"mq-finalists-{Guid.NewGuid():N}.json");
        try
        {
            int calls = 0;
            await Assert.ThrowsAsync<InvalidDataException>(() => StandaloneFinalistReconciliation.VerifyAsync(
                new PredictionGuidedSelectionResult { Survivors = [candidate] }, (_, _) =>
                {
                    bool repeat = ++calls == 2;
                    return Task.FromResult(new BenchmarkResult
                    {
                        Evidence = new() { ModelSha256 = repeat && !invalidMetric ? "second" : "first" },
                        ModelSizeBytes = 20,
                        Perplexity = new() { ["general"] = new() { Ppl = 3,
                            Kld = repeat ? invalidMetric ? double.NaN : .009 : .02 } },
                    });
                }, new FinalRealBenchmarkEliminationService(), report, default));
            Assert.Equal(2, calls);
            Assert.False(File.Exists(report));
        }
        finally
        {
            File.Delete(report);
        }
    }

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

    [Fact]
    public async Task Displaced_candidate_gets_fresh_scores_when_its_dominator_no_longer_wins()
    {
        var better = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0);
        var worse = HybridQuant.CreatePureBaseline(BaselineQuants.Q4_K_M);
        var leader = new BenchmarkSnapshotRecord { Quant = better, Config = (TensorConfig)better, Kld = .01, Ppl = 3, SizeBytes = 20 };
        var challenger = new BenchmarkSnapshotRecord { Quant = worse, Config = (TensorConfig)worse, Kld = .03, Ppl = 3, SizeBytes = 21 };
        string path = Path.GetTempFileName();
        try
        {
            var calls = new List<BenchmarkSnapshotRecord>();
            var survivors = await StandaloneFinalistReconciliation.VerifyAsync(new PredictionGuidedSelectionResult
            {
                Survivors = [leader],
                Eliminations = [new() { Eliminator = leader, Eliminated = challenger }],
            }, (snapshot, _) =>
            {
                calls.Add(snapshot);
                return Task.FromResult(new BenchmarkResult
                {
                    Evidence = new(),
                    ModelSizeBytes = snapshot.SizeBytes,
                    Perplexity = new() { ["general"] = new() { Ppl = 3, Kld = snapshot == leader ? .04 : .029 } },
                });
            }, new FinalRealBenchmarkEliminationService(), path, default);
            Assert.Equal(challenger.CandidateIdentity, survivors[0].CandidateIdentity);
            Assert.Equal(new[] { leader, leader, challenger, challenger }, calls);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
