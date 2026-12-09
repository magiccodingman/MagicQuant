using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class NativeTensorPackEncoderTests
{
    [Theory]
    [InlineData("BF16", "7680,2048", "Q8_0", true)]
    [InlineData("BF16", "7680,2048", "Q6_K", true)]
    [InlineData("BF16", "4,8192", "Q8_0", false)]
    [InlineData("BF16", "4096,2048,256", "Q8_0", false)]
    [InlineData("F32", "7680,2048", "Q8_0", false)]
    [InlineData("BF16", "7680,2048", "IQ1_S", false)]
    public void Geometry_gate_preserves_conventional_encoding_for_unqualified_inputs(
        string type, string shape, string target, bool eligible)
    {
        var tensor = new IndexedTensor("weight", type, shape, 64, 1024, "fixture");
        if (eligible)
            NativeTensorPackEncoder.ValidateGeometry(tensor, target, 4);
        else
            Assert.Throws<InvalidDataException>(() => NativeTensorPackEncoder.ValidateGeometry(tensor, target, 4));
    }
}
