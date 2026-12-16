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
        var reason = NativeConversionBlocker(metadata, weight, "IQ3_S");
        Assert.Equal("unsupported-retained-source-scale-layout", reason);
        metadata.TensorTypes["dense.weight"] = "BF16";
        Assert.Equal("native-reencoding-cannot-establish-destination-companions",
            NativeConversionBlocker(metadata, "dense.weight", "NVFP4"));

        var proposal = new Proposal(weight, "experts", Preservation.Competitive,
            new("NVFP4", 4, 100), "IQ3_S", 3, new("IQ3_S", 3, 70), reason);

        var decision = Assert.Single(Resolve([proposal], competitive: true));
        Assert.True(decision.PreservesNative);
        Assert.Equal(reason, decision.Reason);
    }

    [Fact]
    public void Scaled_nvfp4_keeps_companions_and_only_releases_supported_weight_layout()
    {
        const string weight = "blk.0.ffn_down_exps.weight";
        const string scale = "blk.0.ffn_down_exps.scale";
        const string input = "blk.0.ffn_down_exps.input_scale";
        var metadata = new GgufTensorReadResult
        {
            TensorTypes = { [weight] = "NVFP4", [scale] = "F32", [input] = "F32" },
            TensorShapes = { [weight] = "256,64,3", [scale] = "3", [input] = "3" },
            ProtectedTensors = { [weight] = new("NVFP4", "256,64,3", 27648, "weight-digest") },
            EncodingLayouts = { ["IQ3_S"] = new(256, 110), ["IQ4_NL"] = new(32, 18) },
            ProtectedOptions = System.Text.Json.JsonSerializer.SerializeToElement(new Dictionary<string, object>
            {
                ["general.tensor_extra.prec_a4"] = new Dictionary<string, bool> { [weight] = false },
            }),
        };

        var strict = new HashSet<string>();
        Assert.True(CanReleaseFormatFreeze(metadata, weight, "IQ3_S", strict));
        Assert.False(CanReleaseFormatFreeze(metadata, weight, "IQ4_NL", strict));
        Assert.False(CanReleaseFormatFreeze(metadata, weight, "IQ3_S", new HashSet<string> { weight }));

        metadata.TensorShapes[scale] = "64,3";
        Assert.True(CanReleaseFormatFreeze(metadata, weight, "IQ3_S", strict));
        metadata.TensorShapes[input] = "64,3";
        Assert.False(CanReleaseFormatFreeze(metadata, weight, "IQ3_S", strict));
    }

    [Fact]
    public void Row_encoder_requires_an_approved_smaller_packed_conversion()
    {
        var source = new IndexedTensor("experts.weight", "NVFP4", "256,64,3", 0, 27648, "payload");
        Assert.False(CalibratedDenseEncodingScope.Supports(source, "Q3_K"));
        Assert.True(CalibratedDenseEncodingScope.Supports(source, "Q3_K", allowPacked: true));
        Assert.Equal(21120, CalibratedDenseEncodingScope.PayloadBytes(source, "Q3_K"));
        Assert.False(CalibratedDenseEncodingScope.Supports(source, "IQ4_NL", allowPacked: true));
        Assert.False(CalibratedDenseEncodingScope.Supports(source with { Length = 27000 }, "Q3_K", allowPacked: true));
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
    public void Competitive_clone_manifest_round_trips_and_checks_the_exact_source_and_map()
    {
        const string weight = "blk.0.ffn_down_exps.weight";
        const string table = "per_layer_token_embd.weight";
        string digest = new('a', 64);
        var manifest = new MagicQuant.Models.MagicQuantCloneArtifact
        {
            TensorTypes = { [weight] = "IQ3_S", [table] = "F8_E4M3" },
            CompetitiveSourceReplay = new(digest,
                new Dictionary<string, MagicQuant.Models.CompetitiveTensorLayout> { [weight] = new("MXFP4", "IQ3_S", 220) },
                ["example|competitive-native-v1"]),
        };
        var source = new GgufTensorReadResult
        {
            TensorTypes = { [weight] = "MXFP4", [table] = "F8_E4M3" },
            TensorShapes = { [weight] = "256,2", [table] = "256,2" },
            ProtectedTensors = { [weight] = new("MXFP4", "256,2", 272, "expert"), [table] = new("F8_E4M3", "256,2", 512, "table") },
            EncodingLayouts = { ["IQ3_S"] = new(256, 110) },
        };
        var loaded = System.Text.Json.JsonSerializer.Deserialize<MagicQuant.Models.MagicQuantCloneArtifact>(
            System.Text.Json.JsonSerializer.Serialize(manifest))!;
        var replay = Assert.IsType<MagicQuant.Models.CompetitiveSourceReplay>(loaded.CompetitiveSourceReplay);
        var strict = new HashSet<string>(StringComparer.Ordinal) { table };
        QuantizationService.ValidateCompetitiveReplay(replay, digest, source, loaded.TensorTypes, strict);
        Assert.Throws<InvalidDataException>(() =>
            QuantizationService.ValidateCompetitiveReplay(replay, new string('b', 64), source, loaded.TensorTypes, strict));
        strict.Add(weight);
        Assert.Throws<InvalidDataException>(() =>
            QuantizationService.ValidateCompetitiveReplay(replay, digest, source, loaded.TensorTypes, strict));
        strict.Remove(weight);
        loaded.TensorTypes[weight] = "Q8_0";
        Assert.Throws<InvalidDataException>(() =>
            QuantizationService.ValidateCompetitiveReplay(replay, digest, source, loaded.TensorTypes, strict));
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
