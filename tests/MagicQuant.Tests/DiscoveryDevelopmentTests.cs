using MagicQuant.Configuration;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class DiscoveryDevelopmentTests
{
    [Fact]
    public void Control_is_unchanged_and_conflicting_stops_are_rejected()
    {
        var d = new RuntimeDiscoveryConfig();
        DiscoveryDevelopment.Validate(d);
        Assert.Null(d.StopAfter);
        Assert.False(d.ResumeIsolation || d.TraceDecisions || d.DeduplicateValidationMaps);
        d.StopAfter = "unknown";
        Assert.Throws<ArgumentException>(() => DiscoveryDevelopment.Validate(d));
        d.StopAfter = "prediction";
        d.ResumeMeasuredFrontierSha256 = new string('a', 64);
        Assert.Throws<ArgumentException>(() => DiscoveryDevelopment.Validate(d));
        d.StopAfter = "selection";
        d.LocalSubdivision = new() { ParentEvidence = new string('b',64), DonorEvidence = new string('c',64),
            Group = "ffn", LayersPerBand = 2, MaxProposals = 1 };
        DiscoveryDevelopment.Validate(d);
        d.LocalSubdivision.MaxProposals = 0;
        Assert.Throws<ArgumentException>(() => DiscoveryDevelopment.Validate(d));
    }

    [Fact]
    public void Historical_lookup_and_native_mtp_projection_are_separate()
    {
        TensorRecipeEntry E(int layer, long bytes) => new($"blk.{layer}.up.weight", "source", "Q8_0", "128", bytes, bytes.ToString());
        TensorRecipe Map(params TensorRecipeEntry[] entries) =>
            new(TensorInventoryStore.IdentifyRecipe("directory", entries), "source", "directory", entries);
        var parent = Map(E(1,64), E(2,64), E(40,96));
        var donor = Map(E(1,31), E(2,32), E(40,32));
        var current = new[] { E(40,128) }.ToDictionary(t => t.TensorName);
        var row = Assert.Single(LocalGraphSubdivision.Propose(parent, donor, n => n != E(2,64).TensorName, 1,32,current));
        Assert.Equal(Map(E(1,31), E(2,64), E(40,96)).Sha256, row.Recipe);
        Assert.Equal(Map(E(1,31), E(2,64), E(40,128)).Sha256, row.ProjectedRecipe);
        Assert.Equal(-32, row.AlignedDelta);
        Assert.Equal(32, row.MtpAlignedDelta);
        Assert.Empty(LocalGraphSubdivision.Propose(parent, parent, _ => true, 1,32,current));
        current.Clear();
        Assert.Throws<InvalidDataException>(() => LocalGraphSubdivision.Propose(parent, donor, _ => true, 1,32,current).ToArray());
    }
}
