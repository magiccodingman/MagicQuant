using MagicQuant.Configuration;
using MagicQuant.Services;
using MagicQuant.Models;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class IncrementalSearchTests
{
    [Fact]
    public void Unchanged_parent_widening_is_not_a_new_precision_increase()
    {
        var source = new TensorRecipeEntry("blk.4.ssm_alpha.weight","src","BF16","2048,32",131072,"a");
        var parent = source with { Type="F32",Length=262144,PayloadSha256="b",BackingSourceSha256="p" };
        Assert.True(IncrementalSearch.InheritedAlpha(source,parent,parent));
        Assert.False(IncrementalSearch.InheritedAlpha(source,source,parent));
        Assert.False(IncrementalSearch.InheritedAlpha(source,parent,parent with { PayloadSha256="c" }));
        Assert.False(IncrementalSearch.InheritedAlpha(source with { Shape="8" },parent,parent));
        var other = parent with { TensorName="blk.4.attn_q.weight" };
        Assert.False(IncrementalSearch.InheritedAlpha(source with { TensorName=other.TensorName },other,other));
    }

    [Fact]
    public void Mixed_label_requires_reviewed_native_reference()
    {
        var native = new BenchmarkSnapshotRecord { Quant = HybridQuant.CreatePureBaseline(BaselineQuants.GetNativeQuant()) };
        Assert.True(FinalArtifactNamingService.MixedNative(native,true));
        Assert.False(FinalArtifactNamingService.MixedNative(native,false));
        Assert.False(FinalArtifactNamingService.MixedNative(new BenchmarkSnapshotRecord {
            Quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0) },true));
    }

    [Fact]
    public void Joint_winner_without_disjoint_complement_skips_interaction()
    {
        Assert.Null(IncrementalSearch.SelectInteraction([
            ("routed-up-gate", ["up","gate"], 10), ("up", ["up"], 9), ("gate", ["gate"], 8)
        ], _ => throw new InvalidOperationException("Overlapping roles must not be ranked.")));
    }

    [Fact]
    public void Joint_winner_ranks_only_disjoint_roles_by_gain_plus_uncertainty()
    {
        var result = IncrementalSearch.SelectInteraction([
            ("routed-up-gate", ["up","gate"], 10), ("up", ["up"], 9),
            ("down", ["down"], 5), ("shared", ["shared"], 4)
        ], role => role == "shared" ? 2 : 0);
        Assert.True(result.HasValue);
        Assert.Equal(new[]{"up","gate","shared"}, result.Value.Names);
        Assert.Equal(14d, result.Value.Gain);
    }

    [Fact]
    public void Publishers_vote_once_and_conflicting_variants_abstain()
    {
        var donor = new Dictionary<string,string>{{"x","A"},{"y","A"},{"z","A"}};
        var other = new Dictionary<string,string>{{"x","A"},{"y","B"},{"z","A"}};
        var variant = new Dictionary<string,string>(other) { ["z"]="B" };
        var result = IncrementalSearch.Consensus(["x","y","z"],donor,
            [("p",donor),("P",donor),("q",other),("q",variant)]);
        Assert.Equal(new[]{"x"},result.Agreement);
        Assert.Equal(new[]{"y"},result.Disagreement);
        Assert.Equal(new[]{"z"},result.Abstention);
        var opposed = IncrementalSearch.Consensus(["y"],donor,[("p",other),("q",variant)]);
        Assert.Equal(new[]{"y"},opposed.Opposition);
    }

    [Fact]
    public void Sparse_parity_and_joint_experts_use_actual_layer_numbers()
    {
        var joint = IncrementalSearch.JointExperts([("ffn_up_exps",["blk.2.up","blk.4.up","blk.5.up"]),
            ("ffn_gate_exps",["blk.2.gate","blk.4.gate"])]);
        Assert.Equal(4,joint.Length);
        var (even,odd) = IncrementalSearch.Split(joint.Append("blk.7.up").ToArray(),true);
        Assert.Equal(joint,even);
        Assert.Equal(new[]{"blk.7.up"},odd);
    }

    [Fact]
    public void Refresh_reduces_gap_and_penalizes_dominated_forecast()
    {
        var wide = IncrementalSearch.GapWeight(15,0.2,[(10,0.2),(20,0.1)]);
        Assert.True(wide > IncrementalSearch.GapWeight(15,0.2,[(10,0.2),(16,0.15),(20,0.1)]));
        Assert.True(wide > IncrementalSearch.GapWeight(15,0.5,[(10,0.2),(20,0.1)]));
    }

    [Fact]
    public void Same_parent_different_recipes_survive_diagnostic_dedup()
    {
        var a = new BenchmarkSnapshotRecord { NormalizedRecipeIdentity="a" };
        var b = new BenchmarkSnapshotRecord { NormalizedRecipeIdentity="b" };
        var c = new BenchmarkSnapshotRecord { NormalizedRecipeIdentity="c" };
        var edges = FinalReleaseMetadataService.BuildReplacementMap([
            new BaselineEliminationRecord { Eliminated = b, Eliminator = a },
            new BaselineEliminationRecord { Eliminated = c, Eliminator = b }]);
        Assert.Equal(2,edges.Count);
        Assert.Equal(2,FinalReleaseMetadataService.ResolveTransitiveReplacements(a.CandidateIdentity,edges).Count);
        Assert.Same(c,Assert.Single(FinalReleaseMetadataService.ResolveTransitiveReplacements(b.CandidateIdentity,edges)).Eliminated);
    }

    [Fact]
    public async Task Map_dedup_preserves_logical_ids_and_separates_changed_or_unknown_inputs()
    {
        var work = new[]{"a","b","c","d","e"}.Select(k => new RequiredSamplePlan { Key=k }).ToArray();
        var result = await QuantizationService.GroupEquivalentRequestsAsync(work, plan =>
            Task.FromResult(plan.Key switch { "a" or "b" => "same-protected-map", "c" => "changed-imatrix", _ => null }));
        Assert.Equal(new[]{"a","a","c","d","e"},work.Select(p => result[p.Key]));
    }

    [Fact]
    public void Resume_only_considers_group_rows_and_preserves_learning()
    {
        var plan = new RequiredSamplePlan { Quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0),
            Kind = RequiredSampleKind.GroupIsolationProbe };
        Assert.False(QuantizationService.CanRestoreProbe(plan));
        plan.Quant = HybridQuant.CreateExactBlanket(BaselineQuants.Q8_0,[TReg.AttnQ],TensorWeightScheme.BF16);
        Assert.True(QuantizationService.CanRestoreProbe(plan));
        plan.Kind = RequiredSampleKind.GroupIsolationContinuation;
        Assert.True(QuantizationService.CanRestoreProbe(plan));
        plan.Kind = RequiredSampleKind.BaseOnlyIsolation;
        Assert.False(QuantizationService.CanRestoreProbe(plan));
    }

    [Fact]
    public void Repeated_local_loads_across_stages_keep_the_same_point()
    {
        var cache = new Dictionary<string,object?>();
        var seen = new Dictionary<string,object> { ["recipe"] = new object() };
        foreach (var stage in new[] { "A2", "A3", "A4" })
            Assert.Same(seen["recipe"], IncrementalSearch.ResolvePoint(cache,"winner",seen,"recipe",
                () => throw new InvalidOperationException(stage)));
    }

    [Fact]
    public async Task Both_siblings_run_before_any_descendant()
    {
        var calls = new List<string>();
        await IncrementalSearch.RefineAsync(["a","b","c","d"],false,
            names => { calls.Add(string.Concat(names)); return Task.FromResult(true); },
            names => { calls.Add("child-" + names[0]); return Task.CompletedTask; });
        Assert.Equal(new[]{"ab","cd","child-a","child-c"}, calls);
    }

    [Fact]
    public void Gap_can_improve_while_larger_than_parent()
    {
        BenchmarkSnapshotRecord[] prior = [new(){SizeBytes=80,Kld=.3},new(){SizeBytes=100,Kld=.1}];
        Assert.True(IncrementalSearch.ImprovesGap(new(){SizeBytes=89,Kld=.2},prior,new()));
        Assert.False(IncrementalSearch.ImprovesGap(new(){SizeBytes=90,Kld=.4},prior,new()));
        Assert.False(IncrementalSearch.ImprovesGap(new(){SizeBytes=89,Kld=.2},prior,
            new(){ MinimumBytes = 12, MinimumGain = .11 }));
    }

    [Fact]
    public void Explicitly_frozen_experts_do_not_enter_either_direction()
    {
        string n = "blk.1.ffn_down_exps.weight";
        TensorRecipeEntry expert = new(n,"source","NVFP4","1024,1024,256",150994944,"native");
        var source = new TensorRecipe("a","source","dir",[expert]);
        var released = source with { Entries = [expert with { Type = "IQ3_S", Length=115343360, PayloadSha256 = "iq" }] };
        var mask = new HashSet<string>{n};
        Assert.Empty(IncrementalSearch.Roles(source,released,mask));
        Assert.Empty(IncrementalSearch.Roles(released,source,mask));
        mask.Clear();
        Assert.Single(IncrementalSearch.Roles(source,released,mask));
        Assert.Single(IncrementalSearch.Roles(released,source,mask));
    }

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
