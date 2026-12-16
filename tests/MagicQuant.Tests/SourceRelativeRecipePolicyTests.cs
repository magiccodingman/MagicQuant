using MagicQuant.Services;
using static MagicQuant.Services.SourceRelativeRecipePolicy;
using Xunit;

namespace MagicQuant.Tests;

public class SourceRelativeRecipePolicyTests
{
    [Fact]
    public void Competitive_resolution_preserves_strict_and_equal_bit_weights()
    {
        Proposal[] recipe =
        [
            new("expert", "mixed", Preservation.Competitive, new("NVFP4", 4, 90), "Q4_K", 4, new("Q4_K", 4, 80)),
            new("lower", "mixed", Preservation.Competitive, new("NVFP4", 4, 90), "IQ3_S", 3, new("IQ3_S", 3, 70)),
            new("dense", "mixed", Preservation.Mutable, new("BF16", 16, 100), "Q8_0", 8, new("Q8_0", 8, 60)),
            new("table", "engram", Preservation.Strict, new("F8_E4M3", 8, 200), "Q4_K", 4, new("Q4_K", 4, 100)),
            new("unsupported", "mixed", Preservation.Competitive, new("NVFP4", 4, 90), "IQ2_S", 2, null),
        ];

        var preserved = Resolve(recipe, competitive: false).ToDictionary(decision => decision.Name);
        var competitive = Resolve(recipe, competitive: true).ToDictionary(decision => decision.Name);

        Assert.True(preserved["lower"].PreservesNative);
        Assert.False(competitive["lower"].PreservesNative);
        Assert.False(competitive["dense"].PreservesNative);
        Assert.True(competitive["expert"].PreservesNative);
        Assert.True(competitive["table"].PreservesNative);
        Assert.True(competitive["unsupported"].PreservesNative);
    }

    [Fact]
    public void Projection_uses_runtime_block_geometry_and_rejects_unaligned_rows()
    {
        var metadata = new GgufTensorReadResult
        {
            TensorShapes = { ["packed"] = "256,3,2", ["unaligned"] = "16,4" },
            EncodingLayouts = { ["Q8_0"] = new(32, 34) },
        };

        Assert.Equal(1632L, ProjectEncodedBytes(metadata, "packed", "Q8_0"));
        Assert.Null(ProjectEncodedBytes(metadata, "unaligned", "Q8_0"));
        Assert.Null(ProjectEncodedBytes(metadata, "packed", "unknown"));
    }

    [Fact]
    public void Companion_bound_source_keeps_the_native_block_and_explains_why()
    {
        const string weight = "blk.0.ffn_down_exps.weight";
        var metadata = new GgufTensorReadResult
        {
            TensorTypes = { [weight] = "NVFP4", ["blk.0.ffn_down_exps.scale"] = "F32" },
        };
        var companions = CompanionNames(metadata, weight);
        Assert.Equal(new[] { "blk.0.ffn_down_exps.scale" }, companions);
        var reason = NativeConversionBlocker("NVFP4", "IQ3_S", companions.Length > 0);
        Assert.Equal("native-reencoding-does-not-apply-source-companions", reason);
        Assert.Null(NativeConversionBlocker("MXFP4", "IQ3_S", hasCompanions: false));
        Assert.Equal("native-reencoding-cannot-establish-destination-companions",
            NativeConversionBlocker("BF16", "NVFP4", hasCompanions: false));

        var proposal = new Proposal(weight, "experts", Preservation.Competitive,
            new("NVFP4", 4, 100), "IQ3_S", 3, new("IQ3_S", 3, 70), reason);

        var decision = Assert.Single(Resolve([proposal], competitive: true));
        Assert.True(decision.PreservesNative);
        Assert.Equal(reason, decision.Reason);
    }

    [Fact]
    public void Competitive_replay_only_releases_the_exact_eligible_unscaled_weight()
    {
        const string weight = "blk.0.ffn_down_exps.weight";
        const string scale = "blk.0.ffn_down_exps.scale";
        var source = new GgufTensorReadResult
        {
            TensorTypes = { [weight] = "MXFP4" },
            TensorShapes = { [weight] = "256,2" },
            ProtectedTensors = { [weight] = new("MXFP4", "256,2", 272, "native-digest") },
            EncodingLayouts = { ["IQ3_S"] = new(256, 110), ["Q4_K"] = new(256, 144) },
        };
        var empty = new HashSet<string>(StringComparer.Ordinal);
        Assert.True(CanReleaseFormatFreeze(source, weight, "IQ3_S", empty));
        Assert.False(CanReleaseFormatFreeze(source, weight, "Q4_K", empty));
        Assert.False(CanReleaseFormatFreeze(source, weight, "IQ3_S", new HashSet<string> { weight }));
        source.TensorTypes[scale] = "F32";
        Assert.False(CanReleaseFormatFreeze(source, weight, "IQ3_S", empty));
    }

    [Fact]
    public void Oversized_group_is_restored_without_discarding_other_groups()
    {
        Proposal[] recipe =
        [
            new("expansion", "wide", Preservation.Mutable, new("Q4_K", 4, 100), "Q8_0", 8, new("Q8_0", 8, 160)),
            new("savings", "wide", Preservation.Mutable, new("BF16", 16, 100), "Q8_0", 8, new("Q8_0", 8, 60)),
            new("companion-cost", "narrow", Preservation.Competitive, new("NVFP4", 4, 90), "IQ3_S", 3, new("IQ3_S", 3, 90)),
            new("independent", "narrow", Preservation.Mutable, new("BF16", 16, 100), "Q8_0", 8, new("Q8_0", 8, 60)),
        ];

        var resolved = Resolve(recipe, competitive: true).ToDictionary(decision => decision.Name);

        Assert.Equal("larger-than-native-group", resolved["expansion"].Reason);
        Assert.True(resolved["savings"].PreservesNative);
        Assert.True(resolved["companion-cost"].PreservesNative);
        Assert.False(resolved["independent"].PreservesNative);
    }
}
