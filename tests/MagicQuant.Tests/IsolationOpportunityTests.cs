using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public class IsolationOpportunityTests
{
    private static TensorRecipe Map(long shared, long packed = 800, long scale = 8) => new(
        "recipe", "source", "directory",
        [
            new("blk.0.attn_q.weight", "source", "NVFP4", "128", packed, $"packed-{packed}"),
            new("blk.0.attn_q.scale", "source", "F32", "2", scale, $"scale-{scale}"),
            new("blk.1.attn_q.weight", "source", "BF16", "50", shared, $"shared-{shared}")
        ]);

    private static IsolationOpportunity Assess(params (ulong, TensorRecipe?)[] donors) =>
        IsolationOpportunity.Assess(TReg.AttnQ, 10000, Map(100), donors,
            ["blk.0.attn_q.weight", "blk.0.attn_q.scale"], .04);

    [Fact]
    public void SmallWholeSavingsKeepBothSharedDonorsAndCountConditionalScales()
    {
        var result = Assess((9950, Map(50)), (9940, Map(40)), (9992, Map(100, 800, 0)));
        Assert.Equal(new[] { true, true, true }, result.Keep);
        Assert.Contains("mutable=100 B, conditional=8 B", result.Reason);
        Assert.True(Assert.Single(Assess((9950, Map(50))).Keep));
        // A smaller expert payload can be offset by a larger companion.
        Assert.False(Assert.Single(Assess((9996, Map(100, 795, 16))).Keep));
        var competitive = Assess((9950, Map(50)), (9900, Map(100, 700, 4)));
        Assert.Contains("conditional=808 B", competitive.Reason);
        Assert.Equal(new[] { true, true }, competitive.Keep);
    }

    [Fact]
    public void NominalNoOpCannotVetoAlternative() =>
        Assert.Equal(new[] { false, true }, Assess((10000, Map(100)), (9970, Map(70))).Keep);

    [Fact]
    public void UnhelpfulAndPaddedChoicesCanStillBeRejected() =>
        Assert.Equal(new[] { false, false, false }, Assess((10000, Map(100)), (9999, Map(99)), (10000, Map(50))).Keep);

    [Fact]
    public void StandaloneMeasurementDoesNotImplyNoLocalBenefit() =>
        Assert.True(Assert.Single(Assess((9990, null)).Keep));
}
