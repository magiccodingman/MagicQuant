using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class CloneArtifactEvidenceTests
{
    [Fact]
    public void Build_identity_changes_with_map_source_matrix_tool_and_subset_policy()
    {
        var map = new Dictionary<string, string> { ["b"] = "Q4_K", ["a"] = "Q8_0" };
        string Hash(string source = "source", string tool = "tool", string? matrix = null,
            bool subset = false, int threads = 4, IReadOnlyDictionary<string, string>? tensors = null) =>
            CloneArtifactEvidenceService.ComputeRequestHash(source, tool, matrix, "Q8_0", tensors ?? map, subset, null, threads);
        string identity = Hash();
        Assert.Equal(identity, Hash(tensors: new Dictionary<string, string> { ["a"] = "q8_0", ["b"] = "q4_k" }));
        Assert.NotEqual(identity, Hash(source: "different"));
        Assert.NotEqual(identity, Hash(tool: "different"));
        Assert.NotEqual(identity, Hash(matrix: "different"));
        Assert.NotEqual(identity, Hash(subset: true));
        Assert.NotEqual(identity, Hash(threads: 8));
        Assert.NotEqual(identity, Hash(tensors: new Dictionary<string, string> { ["a"] = "Q8_0", ["b"] = "Q5_K" }));
    }

    [Fact]
    public async Task Matching_size_is_not_a_build_proof_and_changed_bytes_invalidate_reuse()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mq-clone-proof-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string artifact = Path.Combine(dir, "artifact.gguf"), proof = Path.Combine(dir, "proof.json");
            await File.WriteAllTextAsync(artifact, "ABCD");
            Assert.False(await CloneArtifactEvidenceService.CanReuseAsync(artifact, proof, "request"));
            await CloneArtifactEvidenceService.WriteAsync(artifact, proof, "request");
            Assert.True(await CloneArtifactEvidenceService.CanReuseAsync(artifact, proof, "request"));
            Assert.False(await CloneArtifactEvidenceService.CanReuseAsync(artifact, proof, "other-request"));
            await File.WriteAllTextAsync(artifact, "WXYZ");
            File.SetLastWriteTimeUtc(artifact, DateTime.UtcNow.AddSeconds(2));
            Assert.False(await CloneArtifactEvidenceService.CanReuseAsync(artifact, proof, "request"));
            await File.WriteAllTextAsync(proof, "broken");
            Assert.False(await CloneArtifactEvidenceService.CanReuseAsync(artifact, proof, "request"));
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
