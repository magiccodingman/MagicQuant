using MagicQuant.Helpers;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class Gemma3CompatibilityTests
{
    [Theory]
    [InlineData("""{"model_type":"gemma3_text","architectures":["Gemma3ForCausalLM"]}""", false, false)]
    [InlineData("""{"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],"vision_config":{}}""", true, true)]
    public void Gemma_vision_sidecar_detection_distinguishes_text_and_multimodal(
        string modelConfig, bool likely, bool strong)
    {
        string model = Directory.CreateTempSubdirectory("mq-gemma-").FullName;
        var previous = Cache.ModelDirectory;
        try
        {
            File.WriteAllText(Path.Combine(model, "config.json"), modelConfig);
            Cache.ModelDirectory = model;
            var detection = new ModelSidecarArtifactService(new PythonManager(model)).DetectVisionCapability();
            Assert.Equal(likely, detection.IsLikelyVisionCapable);
            Assert.Equal(strong, detection.IsStrongSignal);
        }
        finally
        {
            Cache.ModelDirectory = previous;
            Directory.Delete(model, recursive: true);
        }
    }

    [Theory]
    [InlineData("blk.0.attn_q.weight", "attn_q")]
    [InlineData("blk.0.attn_k.weight", "attn_kv")]
    [InlineData("blk.0.attn_output.weight", "attn_output")]
    [InlineData("blk.0.ffn_gate.weight", "ffn_up_gate")]
    [InlineData("blk.0.ffn_down.weight", "ffn_down")]
    [InlineData("blk.0.attn_q_norm.weight", null)]
    [InlineData("blk.0.attn_k_norm.weight", null)]
    [InlineData("blk.0.post_attention_norm.weight", null)]
    [InlineData("blk.0.ffn_norm.weight", null)]
    [InlineData("blk.0.post_ffw_norm.weight", null)]
    public void Gemma_gguf_tensor_names_fit_the_default_profile(string name, string? expectedGroup)
    {
        var groups = TReg.FindMatchingGroups(name);
        if (expectedGroup == null)
        {
            Assert.Empty(groups);
            Assert.True(TReg.IsBaseQuantException(name));
            return;
        }

        Assert.Equal(expectedGroup, Assert.Single(groups).Name);
    }
}
