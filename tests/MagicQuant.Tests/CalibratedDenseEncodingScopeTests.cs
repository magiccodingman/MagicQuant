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

    [Theory]
    [InlineData("blk.0.attn_qkv_gate.weight", "2048,12288", "Q8_0", true)]
    [InlineData("blk.1.attn_qkv_gate.weight", "2048,12288", "Q8_0", false)]
    [InlineData("blk.0.attn_qkv_gate.weight", "2048,6144", "Q8_0", false)]
    [InlineData("blk.1.ple_value.weight", "2048,2048", "Q6_K", true)]
    [InlineData("blk.1.ple_value.weight", "2048,2048", "Q4_K", false)]
    [InlineData("blk.1.ple_conv1d.weight", "2048,2048", "Q8_0", false)]
    [InlineData("token_embd.weight", "2048,248320", "Q8_0", true)]
    [InlineData("output.weight", "2048,248320", "Q8_0", true)]
    [InlineData("output.weight", "2048,248320", "Q6_K", false)]
    public void Qwen_dense_admission_preserves_the_named_native_witness_boundary(
        string name, string shape, string format, bool expected)
    {
        long length = shape.Split(',').Select(long.Parse).Aggregate(2L, (a, b) => a * b);
        var source = new IndexedTensor(name, "BF16", shape, 0, length, new string('a', 64));
        Assert.Equal(expected, CalibratedDenseEncodingScope.Supports("qwen4exp", source, format));
        Assert.False(CalibratedDenseEncodingScope.Supports("qwen4exp", source with { Length = length + 2 }, format));
    }

    [Theory]
    [InlineData("blk.10.ffn_gate_exps.weight", "Q6_K", true)]
    [InlineData("blk.40.ffn_up_exps.weight", "Q8_0", true)]
    [InlineData("blk.39.ffn_down_exps.weight", "Q6_K", true)]
    [InlineData("blk.39.ffn_down_exps.weight", "Q4_K", false)]
    [InlineData("blk.1.ple_conv1d.weight", "Q8_0", false)]
    [InlineData("per_layer_token_embd.weight", "Q8_0", false)]
    public void Expert_admission_requires_verified_operator_format_and_geometry(string name, string format, bool expected)
    {
        var source = new IndexedTensor(name, "BF16", "2048,512,256", 0, 536870912, new string('a', 64));
        Assert.Equal(expected, CalibratedDenseEncodingScope.Supports("qwen4exp", source, format));
        Assert.False(CalibratedDenseEncodingScope.Supports("qwen4exp", source with { Length = source.Length + 2 }, format));
        Assert.False(CalibratedDenseEncodingScope.Supports("qwen4exp", source with { Shape = "2048,512,128" }, format));
    }
}
