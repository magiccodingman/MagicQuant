using MagicQuant.Helpers;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public class OriginalGroupTests : IDisposable
{
    private static readonly TensorGroup Group = TReg.AttnQ;
    private static readonly Dictionary<string, string> Mixed = new()
    {
        ["blk.0.attn_q.weight"] = "BF16",
        ["blk.1.attn_q.weight"] = "NVFP4",
        ["blk.2.attn_q.weight"] = "F32",
        ["token_embd.weight"] = "BF16"
    };

    public OriginalGroupTests()
    {
        RuntimeSearchSpace.ResetForNewModel();
        RuntimeSearchSpace.SetImatrixAvailability(true);
        OriginalGroups.Configure(Mixed, ["blk.1.attn_q.weight"], [Group], true);
    }

    public void Dispose() => RuntimeSearchSpace.ResetForNewModel();

    private static byte[] Choices() => ComboLogic.GetAllowedCandidateIdsPerGroup(BaselineQuants.Q8_0)
        [TReg.All.OrderBy(x => x.UniqueId).ToList().IndexOf(Group)];

    [Fact]
    public void HighProbeSavingsDoNotRemoveOriginalOrViableCompression()
    {
        RuntimeSearchSpace.SuppressBf16TensorChoice(Group);
        var slots = Choices();
        foreach (var choice in new[] { BaselineQuants.OriginalGroup, BaselineQuants.Q8_0, BaselineQuants.Q6_K })
            Assert.Contains(BaselineQuants.EncodeTensorConfigGroupSlot(choice), slots);
        Assert.False(IsolationOptimizationService.ShouldEliminateAsBadTrade(120, 116, 0, .01, 0, .1, 4, out _));
        Assert.True(IsolationOptimizationService.ShouldEliminateAsBadTrade(120, 116, .1, .3, 1, 1, 4, out _));
    }

    [Fact]
    public void EquivalentPrecisionDoesNotMultiplySlots()
    {
        RuntimeSearchSpace.AllowHighPrecisionHybrids = true;
        var precision = TensorWeightScheme.GetCurrentNativePrecisionScheme();
        OriginalGroups.Configure(new Dictionary<string, string> { ["blk.0.attn_q.weight"] = precision.Names[0] }, [], [Group], true);
        Assert.Contains((byte)204, Choices());
        Assert.DoesNotContain(BaselineQuants.EncodeTensorConfigGroupSlot(precision), Choices());
        Assert.True(OriginalGroups.IsAnchor(Group, BaselineQuants.OriginalGroupId));
    }

    [Fact]
    public void OriginalRoundTripsAsMixedPayloadRequest()
    {
        var hybrid = new HybridQuant(new TensorConfig(BaselineQuants.Q8_0.UniqueId, 0, 0, 204, 0, 0, 0, 0, 0, 0));
        Assert.Equal((byte)204, new TensorConfig(hybrid).AttnQ);
        Assert.Equal(TensorWeightScheme.Original, hybrid.Tensors.Single().ExactTensorScheme);
        Assert.Equal(new[] { "blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.2.attn_q.weight" }, OriginalGroups.Names(hybrid));
        Assert.False(OriginalGroups.IsAnchor(Group, BaselineQuants.OriginalGroupId));
        Assert.NotEqual(TensorWeightScheme.Original, BaselineQuants.ResolveExactOverrideScheme(250));
        OriginalGroups.Configure(Mixed, [], [Group], false);
        Assert.DoesNotContain((byte)204, Choices());
    }
}
