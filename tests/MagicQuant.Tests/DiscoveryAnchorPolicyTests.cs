using MagicQuant.Configuration;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class DiscoveryAnchorPolicyTests
{
    [Fact]
    public void Physical_quantization_limit_rejects_concurrent_requests_above_cap()
    {
        int consumed = 0;
        var admitted = new System.Collections.Concurrent.ConcurrentBag<int>();
        Parallel.For(0, 64, _ =>
        {
            try { admitted.Add(QuantizationService.ReservePhysicalQuantization(ref consumed, 7)); }
            catch (InvalidOperationException) { }
        });

        Assert.Equal(7, consumed);
        Assert.Equal(Enumerable.Range(1, 7), admitted.Order());
        Assert.Throws<InvalidOperationException>(() => QuantizationService.ReservePhysicalQuantization(ref consumed, 7));
    }

    [Theory]
    [InlineData(8, "Q8_0")]
    [InlineData(6, "Q6_K")]
    [InlineData(5, "Q5_K")]
    [InlineData(4, "Q4_K_M")]
    [InlineData(3, "IQ3_M")]
    [InlineData(2, "IQ2_M")]
    public void Nominal_family_resolves_by_existing_preference_and_caps_roles(int family, string expected)
    {
        var previous = Config.Current;
        try
        {
            var current = MagicQuantYamlConfig.CreateDefault();
            current.Flags.UseImatrix = true;
            current.Discovery.AnchorBitRange = family;
            Config.Load(current);
            Assert.Equal(expected, BaselineQuants.DiscoveryAnchor.Names[0]);
            foreach (var candidates in new[] {
                BaselineQuants.GetLearningBaselines(true),
                BaselineQuants.GetCombinationCarrierBaselines(true),
                BaselineQuants.GetGroupCombinationCandidates(true, false) })
            {
                Assert.Contains(BaselineQuants.DiscoveryAnchor, candidates);
                Assert.All(candidates, candidate => Assert.True(candidate.BitRange <= family));
            }
        }
        finally { Config.Load(previous); }
    }

    [Fact]
    public void Explicit_q4_0_is_opt_in_and_rejects_conflicting_family()
    {
        var previous = Config.Current;
        try
        {
            var current = MagicQuantYamlConfig.CreateDefault();
            current.Discovery.AnchorBaseline = "q4_0";
            Config.Load(current);
            Assert.Same(BaselineQuants.Q4_0, BaselineQuants.DiscoveryAnchor);
            Assert.Contains(BaselineQuants.Q4_0, BaselineQuants.GetLearningBaselines(false));

            var conflicting = MagicQuantYamlConfig.CreateDefault();
            conflicting.Discovery.AnchorBaseline = "Q4_0";
            conflicting.Discovery.AnchorBitRange = 5;
            Assert.Throws<InvalidOperationException>(() => Config.Load(conflicting));

            var noCalibration = MagicQuantYamlConfig.CreateDefault();
            noCalibration.Discovery.AnchorBitRange = 3;
            Assert.Throws<InvalidOperationException>(() => Config.Load(noCalibration));
        }
        finally { Config.Load(previous); }
        Assert.DoesNotContain(BaselineQuants.Q4_0, BaselineQuants.GetLearningBaselines(false));
    }

    [Theory]
    [InlineData("Q4_0", 6, "Q6_K")]
    [InlineData("Q8_0", 4, "Q4_K_M")]
    public void Candidate_family_ceiling_preserves_the_requested_carrier(string anchor, int ceiling, string expected)
    {
        var previous = Config.Current;
        try
        {
            var current = MagicQuantYamlConfig.CreateDefault();
            current.Discovery.AnchorBaseline = anchor;
            current.Discovery.CandidateMaxBitRange = ceiling;
            Config.Load(current);
            Assert.Equal(anchor, BaselineQuants.DiscoveryAnchor.Names[0]);
            foreach (var candidates in new[] {
                BaselineQuants.GetLearningBaselines(false),
                BaselineQuants.GetGroupCombinationCandidates(false, false) })
            {
                Assert.Contains(BaselineQuants.DiscoveryAnchor, candidates);
                Assert.Contains(candidates, candidate => candidate.Names[0] == expected);
                Assert.All(candidates.Where(candidate => candidate != BaselineQuants.DiscoveryAnchor),
                    candidate => Assert.True(candidate.BitRange <= ceiling));
            }
            Assert.Contains($"_candidate-max-{ceiling}", CombinationDatabasePathService.GetFileName());

            current.Discovery.CandidateMaxBitRange = -1;
            Assert.Throws<InvalidOperationException>(() => Config.Load(current));
        }
        finally { Config.Load(previous); }
    }

    [Fact]
    public void Protected_weights_and_auxiliary_scales_win_over_candidates_and_reject_exact_conflicts()
    {
        var frozen = new Dictionary<string, ProtectedTensor>
        {
            ["blk.0.weight"] = new("NVFP4", "64,1", 36, "weight"),
            ["blk.0.input_scale"] = new("F32", "1", 4, "scale")
        };
        List<QuantizationService.ConcreteTensorOverride> overrides =
        [
            new() { TensorName = "blk.0.weight", SchemeName = "Q4_0" },
            new() { TensorName = "other.weight", SchemeName = "Q4_K" }
        ];
        Assert.Throws<InvalidOperationException>(() =>
            QuantizationService.ApplyProtectedOverrides(frozen, overrides, exact: true));
        QuantizationService.ApplyProtectedOverrides(frozen, overrides, exact: false);
        Assert.Equal("Q4_K", overrides.Single(x => x.TensorName == "other.weight").SchemeName);
        foreach (var (name, identity) in frozen)
        {
            var operation = overrides.Single(x => x.TensorName == name);
            Assert.True(operation.IsProtected);
            Assert.Equal(identity.Scheme, operation.SchemeName);
        }
    }

    [Fact]
    public void Preservation_rejects_repacked_bytes_removed_companions_and_changed_runtime_options()
    {
        const string Weight = "blk.0.weight";
        const string Scale = "blk.0.scale";
        var weight = new ProtectedTensor("NVFP4", "64,1", 36, "unchanged");
        var scale = new ProtectedTensor("F32", "1", 4, "scale");
        var options = System.Text.Json.JsonSerializer.SerializeToElement(new { activation = true });
        var source = new GgufTensorReadResult
        {
            ProtectedTensors = new() { [Weight] = weight, [Scale] = scale },
            ProtectedOptions = options
        };
        var output = new GgufTensorReadResult
        {
            ProtectedTensors = new(source.ProtectedTensors),
            ProtectedOptions = options
        };
        QuantizationService.EnsureProtectedOutputMatches(source, output);

        output.ProtectedTensors[Weight] = weight with { Sha256 = "different" };
        Assert.Throws<InvalidOperationException>(() => QuantizationService.EnsureProtectedOutputMatches(source, output));
        output.ProtectedTensors[Weight] = weight;
        output.ProtectedTensors.Remove(Scale);
        Assert.Throws<InvalidOperationException>(() => QuantizationService.EnsureProtectedOutputMatches(source, output));
        output.ProtectedTensors[Scale] = scale;
        output.ProtectedOptions = System.Text.Json.JsonSerializer.SerializeToElement(new { activation = false });
        Assert.Throws<InvalidOperationException>(() => QuantizationService.EnsureProtectedOutputMatches(source, output));
    }
}
