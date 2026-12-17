using System.Text.Json;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class MeasuredSelectionCheckpointTests
{
    [Fact]
    public void Replay_preserves_the_actual_curation_and_rejects_stale_evidence()
    {
        static BenchmarkSnapshotRecord Row(BaselineQuants baseline, char hash)
        {
            var quant = HybridQuant.CreatePureBaseline(baseline);
            return new() { Config = (TensorConfig)quant, Quant = quant, EvidenceIdentityHash = new string(hash,64),
                Kld = .1, Ppl = 4, SizeBytes = 500 };
        }
        var a = Row(BaselineQuants.Q8_0, 'a');
        var b = Row(BaselineQuants.Q4_K_M, 'b');
        var archive = JsonSerializer.SerializeToElement(new
        {
            schemaVersion = 1, modelId = "native", imatrixIdentity = "matrix",
            measuredCount = 2, curatedCount = 1, unspacedFrontierCount = 2,
            measurements = new[] { a,b }.Select(x => new
            {
                observation = new { key = TensorConfigIdentity.ToKey(x.Config), sizeBytes = x.SizeBytes,
                    kld = x.Kld, ppl = x.Ppl, evidenceIdentityHash = x.EvidenceIdentityHash },
                onUnspacedFrontier = true, inCuratedSelection = x == b, recordedEliminations = Array.Empty<object>()
            })
        });
        var restored = MeasuredSelectionCheckpoint.Restore(archive, "native", "matrix", [a,b]);
        Assert.Same(b, Assert.Single(restored.Survivors));
        Assert.Equal(2, restored.UnspacedFrontier.Count);
        Assert.Throws<InvalidDataException>(() => MeasuredSelectionCheckpoint.Restore(archive, "other", "matrix", [a,b]));
        Assert.Throws<InvalidDataException>(() => MeasuredSelectionCheckpoint.Restore(archive, "native", "other", [a,b]));
        Assert.Throws<InvalidDataException>(() => MeasuredSelectionCheckpoint.Restore(archive, "native", "matrix", [a]));
        Assert.Throws<InvalidDataException>(() => MeasuredSelectionCheckpoint.Restore(archive, "native", "matrix",
            [a, Row(BaselineQuants.Q4_K_M, 'c')]));
    }
}
