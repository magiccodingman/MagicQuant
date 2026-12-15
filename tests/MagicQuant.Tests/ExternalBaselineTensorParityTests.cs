using MagicQuant.Services;
using MagicQuant.Models.Learning;
using MagicQuant.Services.Learning;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public class ExternalBaselineTensorParityTests
{
    [Fact]
    public void Provider_can_omit_only_the_configured_source_protected_component()
    {
        const string table = "per_layer_token_embd.weight";
        var native = Metadata(0, "token_embd.weight", table);
        var provider = Metadata(0, "token_embd.weight");
        Assert.Throws<InvalidOperationException>(() => ExternalBaselineTensorParity.ValidateOrThrow(native, provider, [table]));
        native.ProtectedTensors[table] = new ProtectedTensor("F8_E4M3", "128,160000000", 20480000000L, "");
        Assert.Throws<InvalidOperationException>(() => ExternalBaselineTensorParity.ValidateOrThrow(native, provider));
        Assert.Equal([table], ExternalBaselineTensorParity.ValidateOrThrow(native, provider, [table]).InheritedProtectedCompanions);
    }

    [Fact]
    public void Fused_provider_rows_project_only_to_verified_split_shapes()
    {
        const string fused = "blk.0.attn_qkv_gate.weight";
        const string qkv = "blk.0.attn_qkv.weight";
        const string gate = "blk.0.attn_gate.weight";
        var native = Metadata(0, qkv, gate);
        var provider = Metadata(0, fused);
        native.Architecture = provider.Architecture = "qwen4exp";
        native.TensorShapes[qkv] = "2048,8192";
        native.TensorShapes[gate] = "2048,4096";
        provider.TensorShapes[fused] = "2048,12288";
        provider.TensorTypes[fused] = "Q8_0";

        var parity = ExternalBaselineTensorParity.ValidateOrThrow(native, provider);
        Assert.Equal(fused, parity.ProjectedProviderTensors[qkv]);
        Assert.Equal(fused, parity.ProjectedProviderTensors[gate]);
        Assert.Equal(new[] { fused }, parity.ExternalMetadata.TensorNames);

        provider.TensorShapes[fused] = "2048,12289";
        Assert.Throws<InvalidOperationException>(() => ExternalBaselineTensorParity.ValidateOrThrow(native, provider));
    }

    [Fact]
    public void Protected_packed_companions_inherit_native_and_unrelated_tensor_parity_remains_strict()
    {
        const string weight = "blk.3.ffn_gate_exps.weight";
        const string scale = "blk.3.ffn_gate_exps.scale";
        const string inputScale = "blk.3.ffn_gate_exps.input_scale";
        var native = Metadata(0, weight, scale, "token_embd.weight");
        native.ProtectedTensors[weight] = new ProtectedTensor("NVFP4", "512,1024,256", 1, "");
        native.ProtectedTensors[scale] = new ProtectedTensor("F32", "256", 1024, "");
        var provider = Metadata(0, weight, inputScale, "token_embd.weight");

        var parity = ExternalBaselineTensorParity.ValidateOrThrow(native, provider);
        Assert.Equal([scale], parity.InheritedProtectedCompanions);
        Assert.Equal([inputScale], parity.IgnoredProviderCompanions);
        Assert.Empty(parity.InheritedOptionalTensorNames);

        provider.TensorNames.Remove("token_embd.weight");
        Assert.Throws<InvalidOperationException>(() => ExternalBaselineTensorParity.ValidateOrThrow(native, provider));

        var truth = new Dictionary<string, LearnedTensorTruth>(StringComparer.Ordinal)
        {
            [weight] = new(weight, "NVFP4", LearningSource.InheritedFromNative),
            [scale] = new(scale, "F32", LearningSource.InheritedFromNative),
        };
        var audit = new TensorGroupingAuditService().Audit(truth.Keys.ToArray(), truth);
        Assert.False(audit.HasFatalIssues);
        Assert.True(audit.GroupedByTensor[scale].IsBaseQuantException);
    }

    [Fact]
    public void Qwen4FusedAttentionAndHyperConnectionsHaveExplicitGrouping()
    {
        Assert.True(TReg.IsBaseQuantException("blk.0.ssm_beta_alpha.weight"));
        Assert.True(TReg.IsBaseQuantException("blk.1.ple_conv1d.weight"));

        const string fusedAttention = "blk.3.attn_qkv_gate.weight";
        string[] helpers =
        [
            "blk.3.hc_attn_down.weight",
            "blk.3.hc_attn_down_inject.weight",
            "blk.3.hc_attn_inject.weight",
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
