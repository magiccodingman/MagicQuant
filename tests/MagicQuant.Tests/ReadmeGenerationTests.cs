using MagicQuant.Models;
using MagicQuant.Configuration;
using MQ.DB.Models;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ReadmeGenerationTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Exported_readmes_link_to_the_canonical_project(bool clone)
    {
        string root = Path.Combine(Path.GetTempPath(), "mq-readme-" + Guid.NewGuid().ToString("N"));
        try
        {
            var service = new ReadmeGenerationService();
            string file = clone
                ? await service.GenerateCloneAsync(root, "test", "owner/model", true, [])
                : await service.GenerateAsync(root, "test", [], []);
            string readme = await File.ReadAllTextAsync(file);
            Assert.Contains("[MagicQuant](https://github.com/magiccodingman/MagicQuant)", readme);
            Assert.DoesNotContain("magicquant-wiki", readme, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task Clone_readme_accepts_measured_exact_source_component()
    {
        string root = Path.Combine(Path.GetTempPath(), "mq-readme-" + Guid.NewGuid().ToString("N"));
        try
        {
            var service = new ReadmeGenerationService();
            var artifact = new MagicQuantCloneArtifact
            {
                FileName = "sample.gguf",
                SourcePreservation = new(new string('a', 64), ["table"], ["table"])
            };
            var measured = new CloneArtifactBuildRecord
            {
                ManifestArtifact = artifact,
                ActualSizeBytes = 100,
                MeasuredComponentBytes = 34
            };
            string file = await service.GenerateCloneAsync(root, "sample", "local map", false, [measured]);
            Assert.Contains("sample.gguf", await File.ReadAllTextAsync(file));
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                service.GenerateCloneAsync(root, "sample", "local map", false,
                    [new() { ManifestArtifact = artifact, ActualSizeBytes = 100 }]));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData("per_layer_token_embd.weight", "GPU size (GB)*", true)]
    [InlineData("engram.weight", "GPU size (GB)*", true)]
    [InlineData("other.weight", "Size excl. component (GB)", false)]
    public async Task Clone_reports_full_and_component_excluded_serialized_sizes(string tensor, string header, bool engram)
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var artifact = new MagicQuantCloneArtifact
            {
                FileName = "Model-UD-C-Q3_K_XL.gguf", ShortName = "UD-C-Q3_K_XL",
                SourcePreservation = new(new string('a', 64), [tensor], [tensor])
            };
            var path = await new ReadmeGenerationService().GenerateCloneAsync(root, "test", "local", false, [new()
            {
                ManifestArtifact = artifact, ActualSizeBytes = 39_160_000_000, MeasuredComponentBytes = 20_480_000_000,
                Kld = 0.067166
            }]);
            string card = await File.ReadAllTextAsync(path);
            Assert.Contains(header, card);
            Assert.Contains("| 18.68 | 20.48 | n/a | 39.16 |", card);
            Assert.Equal(engram, card.Contains("Engram can stay in system RAM or on disk"));
            Assert.Contains("**C** = competitive native formats", card);
        }
        finally { Directory.Delete(root, true); }
    }

    [Fact]
    public async Task Ordinary_readme_does_not_suggest_an_engram_or_gpu_size()
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var path = await new ReadmeGenerationService().GenerateCloneAsync(root, "test", "local", false, [new()
            {
                ManifestArtifact = new() { FileName = "Model-MQ-Q4_K_M_1.gguf" }, ActualSizeBytes = 4_000_000_000
            }]);
            string card = await File.ReadAllTextAsync(path);
            Assert.Contains("| Name | Provider | KLD | Size (GB) | Download |", card);
            Assert.DoesNotContain("GPU size (GB)", card);
            Assert.DoesNotContain("**C** = competitive native formats", card);
        }
        finally { Directory.Delete(root, true); }
    }

    [Fact]
    public async Task Export_readme_reports_exact_engram_excluded_savings_and_download_name()
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        var previous = Config.Current;
        try
        {
            const string tensor = "per_layer_token_embd.weight";
            var config = MagicQuantYamlConfig.CreateDefault();
            config.Discovery.ExactSourceComponentTensorNames = [tensor];
            config.Output.OutputNamePrefix = "Qwen4-35B-A3B";
            Config.Load(config);
            var protectedTensor = new ProtectedTensor("F8_E4M3", "shape", 20_480_000_000, new string('a', 64));
            var footprint = ModelResourceFootprint.Measure(39_160_000_000, new GgufTensorReadResult
            {
                TensorNames = [tensor, "trunk"],
                ProtectedTensors = new() { [tensor] = protectedTensor },
                TensorPayloadBytes = new() { [tensor] = 20_480_000_000, ["trunk"] = 18_679_000_000 }
            }, new Dictionary<string, ProtectedTensor> { [tensor] = protectedTensor });
            var quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q4_K_M);
            var snapshot = new BenchmarkSnapshotRecord
            {
                Quant = quant, Config = (TensorConfig)quant, SizeBytes = 39_160_000_000, Kld = .067166, Ppl = 4
            };
            var native = new BenchmarkSnapshotRecord { SizeBytes = 46_030_000_000, Ppl = 4 };
            string path = await new ReadmeGenerationService().GenerateAsync(root, "Qwen4", [new()
            {
                Snapshot = snapshot, DisplayName = "UD-C-Q3_K_XL", ProviderName = "UD",
                FileName = "Qwen4-35B-A3B-UD-C-Q3_K_XL.gguf", SourcePreservationFootprint = footprint
            }], [], pplReference: native);
            string card = await File.ReadAllTextAsync(path);
            Assert.Contains("| UD-C-Q3_K_XL | UD | 0.067166 | 18.68 | 20.48 | 26.89% | 39.16 |", card);
            Assert.Contains("Qwen4-35B-A3B-UD-C-Q3_K_XL.gguf", card);
        }
        finally
        {
            Config.Load(previous);
            Directory.Delete(root, true);
        }
    }
}
