using System.Text.Json;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class NativePublicationTests
{
    private static BenchmarkSnapshotRecord Row(BaselineQuants baseline, ulong bytes, double kld)
    {
        var quant = HybridQuant.CreatePureBaseline(baseline);
        return new() { Quant = quant, Config = (TensorConfig)quant, SizeBytes = bytes, Kld = kld,
            Ppl = 5, EvidenceIdentityHash = new string('a', 64) };
    }

    [Fact]
    public void Reference_stays_in_science_but_neither_consumes_a_slot_nor_extends_span()
    {
        var source = Row(BaselineQuants.GetNativeQuant(), 10000, 0);
        var a = Row(BaselineQuants.Q8_0, 200, .01);
        var b = Row(BaselineQuants.Q6_K, 150, .02);
        var c = Row(BaselineQuants.Q4_K_M, 100, .03);
        var queue = HybridArtifactExportService.ExportQueue([
            new() { Snapshot = source }, new() { Snapshot = a }, new() { Snapshot = b, Enabled = false }]);
        Assert.Same(a, Assert.Single(queue).Snapshot);
        Assert.Contains(source, MeasuredFrontierArchive.Frontier([source,a,b,c]));
        Assert.Equal(3, MeasuredSurvivorSpacing.Apply([source,a,b,c], [], new(), .03).Count);
        Assert.Same(a, Assert.Single(MeasuredSurvivorSpacing.Apply([source,a], [], new(), .03)));
        Assert.Empty(MeasuredSurvivorSpacing.Apply([source], [], new(), .03));
        Assert.True(Row(BaselineQuants.BF16_Hybrid, 100, 0).IsNativeReference);
        Assert.True(Row(BaselineQuants.F16_Hybrid, 100, 0).IsNativeReference);
        Assert.False(new BenchmarkSnapshotRecord { Config = source.Config,
            NormalizedRecipeIdentity = new string('b',64), IsHybrid = true }.IsNativeReference);
        Assert.False(new BenchmarkSnapshotRecord { Config = new TensorConfig(source.Config.BaseQuant,
            1,0,0,0,0,0,0,0,0) }.IsNativeReference);
    }

    [Fact]
    public async Task Legacy_spacing_restores_displaced_candidate_without_diagnosing_source()
    {
        var source = Row(BaselineQuants.GetNativeQuant(), 10000, 0);
        var a = Row(BaselineQuants.Q8_0, 9999, .01);
        var b = Row(BaselineQuants.Q4_K_M, 5000, .05);
        var archive = JsonSerializer.SerializeToElement(new
        {
            schemaVersion = 1, modelId = "m", imatrixIdentity = "i", measuredCount = 3,
            curatedCount = 2, unspacedFrontierCount = 3,
            measurements = new[] { source,a,b }.Select(x => new
            {
                observation = new { key = TensorConfigIdentity.ToKey(x.Config), sizeBytes = x.SizeBytes,
                    kld = x.Kld, ppl = x.Ppl, evidenceIdentityHash = x.EvidenceIdentityHash },
                onUnspacedFrontier = true, inPreSpacingSelection = true, inCuratedSelection = x != a,
                recordedEliminations = x == a ? new[] { new { winnerKey = TensorConfigIdentity.ToKey(source.Config),
                    winnerBytes = source.SizeBytes, winnerKld = 0, reason = "meaningful spacing collapse" } } : []
            })
        });
        var result = MeasuredSelectionCheckpoint.Restore(archive,"m","i",[source,a,b]);
        Assert.Contains(source, result.MeasuredSnapshots);
        Assert.Contains(source, result.UnspacedFrontier);
        Assert.Equal(new[] { a,b }, result.Survivors);
        Assert.Empty(result.Eliminations);
        var config = MagicQuantYamlConfig.CreateDefault();
        config.Discovery.DiagnoseStandaloneFinalists = true;
        Assert.Empty(await StandaloneFinalistReconciliation.ForApprovalAsync(
            new() { Survivors = [source] }, config, (_,_) => throw new Exception(), "", default));
    }
}
