using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class CalibratedDenseEncodingScopeTests
{
    [Theory]
    [InlineData("new-model.weight", "BF16", "2048,512", "IQ4_NL", 589824)]
    [InlineData("blk.3.ffn_up_exps.weight", "BF16", "256,8,4", "IQ3_S", 3520)]
    [InlineData("blk.39.ffn_down_exps.weight", "F16", "256,8,3,2", "Q5_K", 8448)]
    [InlineData("seen-for-the-first-time", "F32", "128", "Q8_0", 136)]
    [InlineData("per_layer_token_embd.weight", "BF16", "128,2", "Q8_0", 272)]
    public void Native_row_geometry_is_independent_of_operator_names_and_expert_count(
        string name, string input, string shape, string output, long expected)
    {
        int scalar = input == "F32" ? 4 : 2;
        long length = shape.Split(',').Select(long.Parse).Aggregate((long)scalar, (a, b) => a * b);
        var tensor = new IndexedTensor(name, input, shape, 0, length, new string('a', 64));
        Assert.True(CalibratedDenseEncodingScope.Supports(tensor, output));
        Assert.Equal(expected, CalibratedDenseEncodingScope.PayloadBytes(tensor, output));
        Assert.False(CalibratedDenseEncodingScope.Supports(tensor with { Length = length + 2 }, output));
    }

    [Theory]
    [InlineData("BF16", "128,4", "Q6_K")]
    [InlineData("BF16", "256,4", "NVFP4")]
    [InlineData("BF16", "256,4", "Q8_1")]
    [InlineData("Q8_0", "256,4", "Q6_K")]
    [InlineData("BF16", "256,4,1,1,1", "Q6_K")]
    public void Unsupported_row_contracts_fail_closed(string input, string shape, string output)
    {
        long length = shape.Split(',').Select(long.Parse).Aggregate(2L, (a, b) => a * b);
        var tensor = new IndexedTensor("weight", input, shape, 0, length, new string('b', 64));
        Assert.False(CalibratedDenseEncodingScope.Supports(tensor, output));
    }
}
