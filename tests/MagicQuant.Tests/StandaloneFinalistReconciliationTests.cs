using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class StandaloneFinalistReconciliationTests
{
    [Theory]
    [InlineData(true, true, false)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, false)]
    [InlineData(true, false, true)]
    public async Task Only_explicit_diagnostic_measures_once_and_never_changes_selection(
        bool graph, bool legacy, bool diagnostic)
    {
        var config = MagicQuantYamlConfig.CreateDefault();
        config.Source.PreferVerifiedTensorGraph = graph;
        config.Discovery.VerifyStandaloneFinalists = legacy;
        config.Discovery.DiagnoseStandaloneFinalists = diagnostic;
        static BenchmarkSnapshotRecord Snapshot(BaselineQuants baseline)
        {
            var quant = HybridQuant.CreatePureBaseline(baseline);
            return new() { Quant = quant, Config = (TensorConfig)quant, Kld = .01, Ppl = 3, SizeBytes = 20 };
        }
        var leader = Snapshot(BaselineQuants.Q8_0);
        var tie = Snapshot(BaselineQuants.Q4_K_M);
        var selection = new PredictionGuidedSelectionResult
        {
            Survivors = [leader],
            Eliminations = [new() { Eliminator = leader, Eliminated = tie }],
        };
        string path = Path.Combine(Path.GetTempPath(), $"mq-{Guid.NewGuid():N}.json");
        try
        {
            int calls = 0;
            var result = await StandaloneFinalistReconciliation.ForApprovalAsync(selection, config, (candidate, _) =>
            {
                Assert.Same(leader, candidate);
                calls++;
                return Task.FromResult(new BenchmarkResult
                {
                    Evidence = new(), ModelSizeBytes = 20,
                    Perplexity = new() { ["general"] = new() { Ppl = 3, Kld = .04 } },
                });
            }, path, default);
            Assert.Same(selection.Survivors, result);
            Assert.Equal(.01, leader.Kld);
            Assert.Equal(diagnostic ? 1 : 0, calls);
            Assert.Equal(diagnostic, File.Exists(path));
        }
        finally { File.Delete(path); }
    }
}
