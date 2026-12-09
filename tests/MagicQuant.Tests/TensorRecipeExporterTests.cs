using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class TensorRecipeExporterTests
{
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
}
