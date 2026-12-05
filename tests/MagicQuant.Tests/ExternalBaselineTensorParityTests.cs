using MagicQuant.Services;
using MagicQuant.Models.Learning;
using MagicQuant.Services.Learning;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public class ExternalBaselineTensorParityTests
{
    [Fact]
    public void Qwen4FusedAttentionAndHyperConnectionsHaveExplicitGrouping()
    {
        Assert.True(TReg.IsBaseQuantException("blk.0.ssm_beta_alpha.weight"));
        Assert.True(TReg.IsBaseQuantException("blk.1.ple_conv1d.weight"));

        const string fusedAttention = "blk.3.attn_qkv_gate.weight";
        string[] helpers =
        [
            "blk.3.hc_attn_down_inject.weight",
            "blk.3.hc_attn_up.weight",
            "blk.3.hc_ffn_down_inject.weight",
            "blk.3.hc_ffn_up.weight",
            "output_hc_down.weight",
            "output_hc_up.weight"
        ];

        var audit = new TensorGroupingAuditService().Audit(
            [fusedAttention, .. helpers], new Dictionary<string, LearnedTensorTruth>());

        Assert.False(audit.HasFatalIssues);
        Assert.Equal(TReg.AttnQ, audit.GroupedByTensor[fusedAttention].PrimaryGroup);
        Assert.Equal(helpers, audit.BaseQuantExceptions.Select(issue => issue.TensorName));
    }

    [Fact]
    public void ShortConvolutionUsesBaseRecipeAndAttentionOutputKeepsItsGroup()
    {
        string[] shortConvTensors =
        [
            "blk.0.shortconv.conv.weight",
            "blk.0.shortconv.in_proj.weight",
            "blk.0.shortconv.out_proj.weight"
        ];
        string[] attentionTensors = ["blk.2.attn_output.weight", "model.layers.2.self_attn.out_proj.weight"];

        var audit = new TensorGroupingAuditService().Audit(
            [.. shortConvTensors, .. attentionTensors],
            new Dictionary<string, LearnedTensorTruth>());

        Assert.False(audit.HasFatalIssues);
        Assert.Equal(shortConvTensors, audit.BaseQuantExceptions.Select(issue => issue.TensorName));
        foreach (string tensor in attentionTensors)
            Assert.Equal(TReg.AttnOutput, audit.GroupedByTensor[tensor].PrimaryGroup);
    }

    [Fact]
    public void ExactTensorSet_IsAccepted()
    {
        var native = Metadata(nextnLayers: 1, "token_embd.weight", "blk.0.attn_q.weight", "blk.64.nextn.eh_proj.weight");
        var external = Metadata(nextnLayers: 1, "token_embd.weight", "blk.0.attn_q.weight", "blk.64.nextn.eh_proj.weight");

        var result = ExternalBaselineTensorParity.ValidateOrThrow(native, external);

        Assert.Empty(result.InheritedOptionalTensorNames);
        Assert.Equal(0, result.OmittedNextnLayerCount);
    }

    [Fact]
    public void MetadataDeclaredTrailingMtpOmission_IsAccepted()
    {
        var native = Metadata(
            nextnLayers: 1,
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.63.ffn_down.weight",
            "blk.64.attn_q.weight",
            "blk.64.nextn.eh_proj.weight");
        var external = Metadata(
            nextnLayers: 0,
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.63.ffn_down.weight");

        var result = ExternalBaselineTensorParity.ValidateOrThrow(native, external);

        Assert.Equal(1, result.OmittedNextnLayerCount);
        Assert.Equal(
            ["blk.64.attn_q.weight", "blk.64.nextn.eh_proj.weight"],
            result.InheritedOptionalTensorNames);
    }

    [Fact]
    public void MissingModelTrunkTensor_IsRejected()
    {
        var native = Metadata(
            nextnLayers: 1,
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.64.nextn.eh_proj.weight");
        var external = Metadata(nextnLayers: 0, "token_embd.weight");

        var ex = Assert.Throws<InvalidOperationException>(
            () => ExternalBaselineTensorParity.ValidateOrThrow(native, external));

        Assert.Contains("blk.0.attn_q.weight", ex.Message, StringComparison.Ordinal);
        Assert.Contains("model-trunk tensors", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void MissingMtpTensorWithoutReducedMetadata_IsRejected()
    {
        var native = Metadata(
            nextnLayers: 1,
            "token_embd.weight",
            "blk.64.nextn.eh_proj.weight");
        var external = Metadata(nextnLayers: 1, "token_embd.weight");

        Assert.Throws<InvalidOperationException>(
            () => ExternalBaselineTensorParity.ValidateOrThrow(native, external));
    }

    [Fact]
    public void PartialOmittedMtpBlock_IsRejected()
    {
        var native = Metadata(
            nextnLayers: 1,
            "token_embd.weight",
            "blk.64.attn_q.weight",
            "blk.64.nextn.eh_proj.weight");
        var external = Metadata(
            nextnLayers: 0,
            "token_embd.weight",
            "blk.64.attn_q.weight");

        Assert.Throws<InvalidOperationException>(
            () => ExternalBaselineTensorParity.ValidateOrThrow(native, external));
    }

    [Fact]
    public void UnexpectedTensor_IsRejectedEvenWhenMtpIsOmitted()
    {
        var native = Metadata(
            nextnLayers: 1,
            "token_embd.weight",
            "blk.64.nextn.eh_proj.weight");
        var external = Metadata(
            nextnLayers: 0,
            "token_embd.weight",
            "unexpected.weight");

        var ex = Assert.Throws<InvalidOperationException>(
            () => ExternalBaselineTensorParity.ValidateOrThrow(native, external));

        Assert.Contains("unexpected.weight", ex.Message, StringComparison.Ordinal);
    }

    private static GgufTensorReadResult Metadata(int nextnLayers, params string[] tensorNames)
    {
        return new GgufTensorReadResult
        {
            Architecture = "qwen35",
            BlockCount = 64 + nextnLayers,
            NextnPredictLayers = nextnLayers,
            TensorNames = tensorNames.ToList(),
            TensorTypes = tensorNames.ToDictionary(x => x, _ => "BF16", StringComparer.Ordinal)
        };
    }
}
