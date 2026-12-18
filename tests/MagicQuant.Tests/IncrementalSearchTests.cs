using MagicQuant.Configuration;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class IncrementalSearchTests
{
    [Fact]
    public void Nextn_requires_matching_evaluator_and_uses_declared_extent()
    {
        var source = new GgufTensorReadResult
        {
            Architecture = "qwen4exp", BlockCount = 6, NextnPredictLayers = 2,
            TensorTypes = new() { ["blk.3.ffn.weight"]="Q8_0", ["blk.4.ffn.weight"]="BF16",
                ["blk.5.scale"]="F32", ["blk.40.weight"]="F16" }
        };
        Assert.Equal(new[]{"blk.4.ffn.weight","blk.5.scale"}, InactiveMtp.Resolve(source,"ppl","ppl"));
        Assert.Empty(InactiveMtp.Resolve(source,"mtp","ppl"));
        source.Architecture = "other";
        Assert.Empty(InactiveMtp.Resolve(source,"ppl","ppl"));
        source.Architecture = "qwen4exp";
        source.NextnPredictLayers = null;
        Assert.Empty(InactiveMtp.Resolve(source,"ppl","ppl"));
    }

    [Fact]
    public void Only_exact_native_mtp_may_replace_historical_payloads()
    {
        var trunk = new TensorRecipeEntry("a","old","Q8_0","128",136,"t");
        var mtp = new TensorRecipeEntry("b","old","Q8_0","128",136,"o");
        var old = new TensorRecipe("a","old","dir",[trunk,mtp]);
        var native = new Dictionary<string,IndexedTensor> { ["b"] = new("b","BF16","128",0,256,"n") };
        var revised = old with { Entries = [trunk, new("b","new","BF16","128",256,"n")] };
        Assert.False(InactiveMtp.SameTrunk(old,old,native));
        Assert.True(InactiveMtp.SameTrunk(old,revised,native));
        Assert.False(InactiveMtp.SameTrunk(old,revised with { Entries = [trunk with { PayloadSha256="x" },revised.Entries[1]] }, native));
        Assert.False(InactiveMtp.SameTrunk(old,revised with { DirectorySha256="changed" }, native));
    }

    [Theory]
    [InlineData(90,100,0,true)]
    [InlineData(90,100,89,false)]
    [InlineData(90,100,90,true)]
    [InlineData(100,100,110,false)]
    [InlineData(0,100,0,false)]
    public void Savings_need_no_q8_anchor_but_respect_manual_cap(long size,long source,int manual,bool fits) =>
        Assert.Equal(fits,IncrementalSearch.Fits(size,source,(ulong)manual));

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Complementary_masks_are_disjoint_and_complete(bool parity)
    {
        var names = new[]{"a","b","c","d","e"};
        var (left,right) = IncrementalSearch.Split(names,parity);
        Assert.Empty(left.Intersect(right));
        Assert.Equal(names,left.Concat(right).Order().ToArray());
        Assert.Equal(parity ? "c" : "b",left[1]);
    }

    [Fact]
    public void Tradeoffs_survive_but_do_not_trigger_unbounded_refinement()
    {
        var policy = new IncrementalDiscoveryOptions { MinimumGain=0.01, MinimumBytes=16 };
        Assert.False(IncrementalSearch.Material(0,0,policy));
        Assert.False(IncrementalSearch.Material(-0.02,64,policy));
        Assert.False(IncrementalSearch.Material(0.02,-64,policy));
        Assert.True(IncrementalSearch.Material(0.02,0,policy));
        Assert.True(IncrementalSearch.Material(0,64,policy));
        Assert.Null(new RuntimeDiscoveryConfig().Incremental);
        Assert.Throws<ArgumentException>(() => DiscoveryDevelopment.Validate(new() { Incremental = new() { MinimumBytes=-1 } }));
    }
}
