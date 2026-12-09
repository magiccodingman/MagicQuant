using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class CalibratedDenseEncodingScopeTests
{
    [Theory]
    [InlineData("lfm3", "blk.17.ffn_gate.weight", "BF16", "2048,7680", "Q3_K", true)]
    [InlineData("lfm3", "blk.17.ffn_down.weight", "BF16", "2048,7680", "Q3_K", false)]
    [InlineData("lfm3", "blk.17.ffn_down.weight", "BF16", "2048,7680", "Q4_K", true)]
    [InlineData("lfm3", "token_embd.weight", "BF16", "2048,7680", "Q6_K", true)]
    [InlineData("lfm3", "token_embd.weight", "BF16", "2048,7680", "Q5_K", true)]
    [InlineData("lfm3", "token_embd.weight", "BF16", "2048,7680", "Q4_K", false)]
    [InlineData("lfm3", "blk.17.ffn_gate.weight", "BF16", "2048,7680,2", "Q6_K", false)]
    [InlineData("lfm3", "blk.17.ffn_gate.weight", "BF16", "128,122880", "Q6_K", false)]
    [InlineData("lfm3", "blk.17.ffn_gate.weight", "F16", "2048,7680", "Q6_K", false)]
    [InlineData("lfm3", "blk.17.ffn_gate.weight", "BF16", "2048,7680", "Q4_0", false)]
    [InlineData("lfm3", "output.weight", "BF16", "2048,7680", "Q6_K", false)]
    [InlineData("lfm3", "blk.2.attn_gate.weight", "BF16", "2048,7680", "F32", true)]
    [InlineData("lfm3", "blk.2.attn_q.weight", "BF16", "2048,7680", "F32", false)]
    [InlineData("qwen4exp", "blk.17.ffn_gate.weight", "BF16", "2048,7680", "Q6_K", false)]
    public void Admission_is_limited_to_observed_dense_operator_and_format_classes(
        string architecture, string name, string sourceType, string shape, string targetType, bool expected)
    {
        var source = new IndexedTensor(name, sourceType, shape, 0, 2L * 2048 * 7680, new string('a', 64));
        Assert.Equal(expected, CalibratedDenseEncodingScope.Supports(architecture, source, targetType));
        Assert.False(CalibratedDenseEncodingScope.Supports(architecture, source with { Length = source.Length + 2 }, targetType));
    }
}
