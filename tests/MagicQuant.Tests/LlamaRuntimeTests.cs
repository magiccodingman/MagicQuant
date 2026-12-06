using System.Diagnostics;
using System.Text.Json;
using MagicQuant.Helpers;
using Xunit;

namespace MagicQuant.Tests;

public sealed class LlamaRuntimeTests
{
    [Theory]
    [InlineData(null, "managed")]
    [InlineData("MANAGED", "managed")]
    [InlineData("pinned-vanilla", "pinned-vanilla")]
    [InlineData("latest-vanilla", "latest-vanilla")]
    public void Runtime_modes_have_an_explicit_selection(string? setting, string expected)
    {
        Assert.Equal(expected, LlamaRuntimeManifest.NormalizeMode(setting));
        Assert.Throws<ArgumentException>(() => LlamaRuntimeManifest.NormalizeMode("latest"));
        var manifest = LlamaRuntimeManifest.Read();
        Assert.True(LlamaRuntimeManifest.IsRevision(manifest.Revision));
    }

    [Fact]
    public void Latest_vanilla_receipt_cannot_activate_as_managed_or_contain_a_patch()
    {
        using var folder = new TempFolder();
        var manifest = LlamaRuntimeManifest.Read();
        string bin = Directory.CreateDirectory(Path.Combine(folder.Root, "build", "bin")).FullName;
        File.WriteAllText(Path.Combine(folder.Root, "convert_hf_to_gguf.py"), "# fixture");
        var hashes = new Dictionary<string, string>();
        foreach (string tool in new[] { "llama-bench", "llama-perplexity", "llama-cli", "llama-quantize", "llama-imatrix" })
        {
            string name = OperatingSystem.IsWindows() ? tool + ".exe" : tool;
            string path = Path.Combine(bin, name);
            File.WriteAllText(path, name);
            hashes[name] = LlamaRuntimeManifest.HashFile(path);
        }

        const string upstreamHead = "00000000aabbccddeeff112233445566778899aa";
        var receipt = new LlamaRuntimeReceipt("latest-vanilla", upstreamHead, null, [],
            new Dictionary<string, string>(), hashes);
        string pathToReceipt = Path.Combine(folder.Root, LlamaRuntimeManifest.ReceiptName);
        void Write(LlamaRuntimeReceipt value) =>
            File.WriteAllText(pathToReceipt, JsonSerializer.Serialize(value, LlamaRuntimeManifest.JsonOptions));

        Write(receipt);
        Assert.Equal(upstreamHead, LlamaBuilder.ValidateReceipt(folder.Root, "latest-vanilla", null, null).Revision);
        Assert.Throws<InvalidDataException>(() =>
            LlamaBuilder.ValidateReceipt(folder.Root, "managed", manifest.Revision, manifest.PatchSha256));
        Write(receipt with { PatchSha256 = manifest.PatchSha256 });
        Assert.Throws<InvalidDataException>(() =>
            LlamaBuilder.ValidateReceipt(folder.Root, "latest-vanilla", null, null));
        Write(receipt);
        File.AppendAllText(Path.Combine(bin, hashes.Keys.First()), "replacement");
        Assert.Throws<InvalidDataException>(() =>
            LlamaBuilder.ValidateReceipt(folder.Root, "latest-vanilla", null, null));
    }

    [Fact]
    public async Task Patch_conflict_leaves_existing_source_untouched()
    {
        using var folder = new TempFolder();
        using (var git = Process.Start(new ProcessStartInfo("git", "init --quiet") { WorkingDirectory = folder.Root }))
        {
            Assert.NotNull(git);
            await git.WaitForExitAsync();
            Assert.Equal(0, git.ExitCode);
        }

        string source = Path.Combine(folder.Root, "test.txt");
        string patch = Path.Combine(folder.Root, "test.patch");
        File.WriteAllText(source, "original\n");
        File.WriteAllText(patch, "--- a/test.txt\n+++ b/test.txt\n@@ -1 +1 @@\n-original\n+patched\n");
        await LlamaBuilder.ApplyPatchAsync(folder.Root, patch);
        Assert.Equal("patched\n", File.ReadAllText(source));
        await Assert.ThrowsAsync<InvalidOperationException>(() => LlamaBuilder.ApplyPatchAsync(folder.Root, patch));
        Assert.Equal("patched\n", File.ReadAllText(source));
    }

    private sealed class TempFolder : IDisposable
    {
        internal string Root { get; } = Directory.CreateTempSubdirectory("mq-runtime-").FullName;

        public void Dispose() => Directory.Delete(Root, recursive: true);
    }
}
