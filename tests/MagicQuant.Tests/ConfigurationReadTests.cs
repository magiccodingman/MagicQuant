using System.Globalization;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ConfigurationReadTests
{
    [Fact]
    public void Read_does_not_mutate_runtime_state_and_cli_decimal_is_culture_independent()
    {
        string file = Path.GetTempFileName();
        var oldCulture = CultureInfo.CurrentCulture;
        string? oldRoot = Cache.MagicQuantDirectory;
        var oldConfig = Config.Current;
        try
        {
            File.WriteAllText(file, "prediction:\n  default_bit_stress_threshold: 5.0\n");
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            var loaded = MagicQuantYamlLoader.Read([
                new CliArg { Name = "config", Value = file },
                new CliArg { Name = "prediction-default-bit-stress-threshold", Value = "7.5" }
            ]);
            Assert.Equal(7.5, loaded.Settings.Prediction.DefaultBitStressThreshold);
            Assert.Same(oldConfig, Config.Current);
            Assert.Equal(oldRoot, Cache.MagicQuantDirectory);
        }
        finally { CultureInfo.CurrentCulture = oldCulture; File.Delete(file); }
    }

    [Fact]
    public void Strict_config_rejects_typos_that_normal_mode_reports()
    {
        string file = Path.GetTempFileName();
        try
        {
            File.WriteAllText(file, "paths:\n  modle_dir: /model\n");
            var arg = new CliArg { Name = "config", Value = file };
            Assert.Single(MagicQuantYamlLoader.Read([arg]).Warnings);
            Assert.Throws<InvalidOperationException>(() => MagicQuantYamlLoader.Read([arg, new CliArg { Name = "strict-config", Value = "" }]));
        }
        finally { File.Delete(file); }
    }

    [Fact]
    public async Task Exact_source_tensor_policy_is_case_sensitive_and_scopes_restart()
    {
        var previous = Config.Current;
        string root = Directory.CreateTempSubdirectory().FullName;
        string yaml = Path.Combine(root, "freeze.yaml");
        try
        {
            await File.WriteAllTextAsync(Path.Combine(root, "MagicQuant.id.json"), """{"Id":"model-fixture"}""");
            await File.WriteAllTextAsync(yaml, """
                source:
                  freeze_tensor_names: [per_layer_token_embd.weight, Other.weight]
                """);
            var settings = MagicQuantYamlLoader.Read([
                new CliArg { Name = "config", Value = yaml },
                new CliArg { Name = "strict-config", Value = "" }
            ]).Settings;
            Config.Load(settings);
            Assert.True(Config.HasSourcePreservation);
            Assert.Equal(new[] { "Other.weight", "per_layer_token_embd.weight" }, Config.FreezeTensorNames);

            string firstId = await MagicQuantModelId.GetRunModelIdAsync(root);
            settings.Source.FreezeTensorNames = ["Other.weight", "per_layer_token_embd.weight", "Other.weight"];
            Assert.Equal(firstId, await MagicQuantModelId.GetRunModelIdAsync(root));

            settings.Source.FreezeTensorNames = ["other.weight", "per_layer_token_embd.weight"];
            Assert.NotEqual(firstId, await MagicQuantModelId.GetRunModelIdAsync(root));

            settings.Source.FreezeTensorNames.Clear();
            Assert.False(Config.HasSourcePreservation);
            Assert.Equal("model-fixture", await MagicQuantModelId.GetRunModelIdAsync(root));
        }
        finally
        {
            Config.Load(previous);
            Directory.Delete(root, true);
        }
    }

    [Fact]
    public void Selected_mode_warns_when_built_in_carrier_roles_are_unavailable()
    {
        string file = Path.GetTempFileName();
        try
        {
            File.WriteAllText(file, """
                baselines:
                  standard_baselines_mode: selected
                  enabled_standard_combination_carriers: [Q8_0, Q6_K, IQ4_XS]
                """);
            var loaded = MagicQuantYamlLoader.Read([
                new CliArg { Name = "config", Value = file },
                new CliArg { Name = "strict-config", Value = "" }
            ]);
            string warning = Assert.Single(loaded.Warnings);
            Assert.Contains("Q6_K, IQ4_XS", warning);
            Assert.DoesNotContain("Q8_0", warning);
            Assert.Equal(new[] { "Q8_0", "Q6_K", "IQ4_XS" }, loaded.Settings.Baselines.EnabledStandardCombinationCarriers);
        }
        finally { File.Delete(file); }
    }
}
