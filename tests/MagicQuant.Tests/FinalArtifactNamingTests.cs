using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class FinalArtifactNamingTests
{
    [Theory]
    [InlineData("TNG", "TNG-Qwen4-35B-A3B-Q8_K_L-preserved", "|preserved-source-relative-v1", "TNG-P-Q8_K_L", "Q8_K_L")]
    [InlineData("UD", "UD-Qwen4-35B-A3B-UD-Q5_K_XL-preserved", "|preserved-source-relative-v1", "UD-P-Q5_K_XL", "Q5_K_XL")]
    [InlineData("UD", "UD-Qwen4-35B-A3B-UD-Q3_K_XL-competitive", "|competitive-native-v1", "UD-C-Q3_K_XL", "Q3_K_XL")]
    [InlineData("BT", "BT-Qwen4-35B-A3B-IQ1_M-competitive", "|competitive-native-v1", "BT-C-IQ1_M", "IQ1_M")]
    [InlineData("ISTA", "ISTA-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-preserved", "|preserved-source-relative-v1", "ISTA-P-IQ2_S", "IQ2_S")]
    [InlineData("MRA", "MRA-Qwen4-35B-A3B.IQ4_XS-competitive", "|competitive-native-v1", "MRA-C-IQ4_XS", "IQ4_XS")]
    [InlineData("BT", "BT-Q4_K_M", "", "BT-Q4_K_M", "BT-Q4_K_M")]
    public void External_policy_names_are_short_and_shared_by_public_outputs(string provider, string name, string suffix, string expected, string family)
    {
        var previous = Config.Current;
        try
        {
            var config = MagicQuantYamlConfig.CreateDefault();
            config.Output.OutputNamePrefix = "Qwen4-35B-A3B-QO-NVFP4";
            Config.Load(config);
            var baseline = BaselineQuants.Q4_K_M with
            {
                Names = [name], CanonicalKey = "donor" + suffix, IsCustomBaseline = true,
                SourceRepository = provider == "ISTA" ? "owner/Qwen4-35B-A3B-GSQ-RCO-GGUF" : "owner/Qwen4-35B-A3B-GGUF",
                SourceFileName = name + ".gguf",
                ShortSourceName = provider
            };
            var quant = HybridQuant.CreatePureBaseline(baseline);
            var snapshot = new BenchmarkSnapshotRecord { Quant = quant, Config = (TensorConfig)quant };
            var service = new FinalArtifactNamingService();
            var context = service.CreateContext([]);
            var names = service.BuildName(snapshot, context);
            Assert.Equal($"Qwen4-35B-A3B-QO-NVFP4-{expected}.gguf", names.FileName);
            Assert.Equal(expected, names.ShortDisplayName);
            Assert.Equal(expected, service.ToPublicArtifactShortName(names.DisplayName, names.FileName));
            Assert.Equal(names.DisplayName, service.BuildDisplayLabel(snapshot, context));
            Assert.Equal(family, names.QuantFamilyOrBaseline);
        }
        finally { Config.Load(previous); }
    }

    [Fact]
    public void Source_relative_labels_keep_distinct_provider_variants()
    {
        var baseline = BaselineQuants.Q4_K_M with
        {
            Names = ["UD-Qwen4-35B-A3B-UD-Q3_K_XL-competitive"],
            CanonicalKey = "donor|competitive-native-v1",
            SourceRepository = "unsloth/Qwen4-35B-A3B-GGUF"
        };
        Assert.Equal("UD-C-Q3_K_XL", FinalArtifactNamingService.BuildExternalTag(baseline, "UD", "MyFinetune"));
        Assert.Equal("UD-P-Q3_K_XL", FinalArtifactNamingService.BuildExternalTag(baseline with
        {
            Names = ["UD-Qwen4-35B-A3B-UD-Q3_K_XL-preserved"], CanonicalKey = "donor|preserved-source-relative-v1"
        }, "UD", "MyFinetune"));
    }
}
