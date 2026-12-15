using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class TensorRecipeExporterTests
{
    [Fact]
    public void Standalone_identity_accepts_offsets_and_order_but_refuses_metadata_or_payload_drift()
    {
        string fingerprint = new('a', 64);
        var metadata = new GgufTensorReadResult { MetadataSha256 = fingerprint };
        var first = new IndexedTensorSource("first", 128, DateTime.UnixEpoch, "first", "one",
            [new("A", "BF16", "2", 64, 4, "bytes-a"), new("B", "BF16", "2", 96, 4, "bytes-b")]);
        var second = first with
        {
            Sha256 = "second",
            DirectorySha256 = "two",
            Tensors = [first.Tensors[1] with { Offset = 64 }, first.Tensors[0] with { Offset = 96 }],
        };

        var original = StandaloneTensorIdentity.Create(first, metadata);
        Assert.True(original.HasSameEffectiveContent(StandaloneTensorIdentity.Create(second, metadata)));
        Assert.False(original.HasSameEffectiveContent(StandaloneTensorIdentity.Create(second with
        {
            Tensors = [second.Tensors[0] with { Sha256 = "changed" }, second.Tensors[1]],
        }, metadata)));
        metadata.MetadataSha256 = new string('b', 64);
        Assert.False(original.HasSameEffectiveContent(StandaloneTensorIdentity.Create(second, metadata)));
    }

    [Fact]
    public void Verification_accepts_new_physical_offsets_for_the_same_effective_payload()
    {
        var recipe = new TensorRecipe("recipe", "source", "directory",
            [new("weight", "donor", "BF16", "2", 4, "bytes")]);
        var output = new IndexedTensorSource("output", 128, DateTime.UnixEpoch, "output", "rewritten-directory",
            [new("weight", "BF16", "2", 112, 4, "bytes")]);
        TensorRecipeExporter.VerifyPayloads(recipe, output);
        Assert.Throws<InvalidDataException>(() => TensorRecipeExporter.VerifyPayloads(recipe,
            output with { Tensors = [output.Tensors[0] with { Sha256 = "corrupt" }] }));
        Assert.Throws<InvalidDataException>(() => TensorRecipeExporter.VerifyPayloads(recipe,
            output with { Tensors = [output.Tensors[0] with { Type = "F16" }] }));
    }

    [Fact]
    public void Protected_readback_reuses_only_matching_tensor_extents_and_preserves_options()
    {
        var metadata = new GgufTensorReadResult
        {
            ProtectedOptions = System.Text.Json.JsonSerializer.SerializeToElement(new { group = "protected" }),
            ProtectedTensors = new() { ["weight"] = new("BF16", "2", 4, "") },
        };
        var readback = new IndexedTensorSource("output", 128, DateTime.UnixEpoch, "output", "directory",
            [new("weight", "BF16", "2", 112, 4, "verified")]);

        TensorRecipeExporter.PopulateProtectedReadback(metadata, readback, ["weight"]);
        Assert.Equal("verified", metadata.ProtectedTensors["weight"].Sha256);
        Assert.Equal("protected", metadata.ProtectedOptions.GetProperty("group").GetString());

        Assert.Throws<InvalidDataException>(() =>
            TensorRecipeExporter.PopulateProtectedReadback(metadata, readback, ["missing"]));
        Assert.Throws<InvalidDataException>(() =>
            TensorRecipeExporter.PopulateProtectedReadback(metadata,
                readback with { Tensors = [readback.Tensors[0] with { Shape = "1,2" }] }, ["weight"]));
    }
}
