using MagicQuant.Models;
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
}
