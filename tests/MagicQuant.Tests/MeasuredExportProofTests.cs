using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class MeasuredExportProofTests
{
    [Fact]
    public async Task Proof_requires_unchanged_inode_and_contract_even_for_same_length_and_mtime()
    {
        if (!OperatingSystem.IsLinux()) return;
        using var directory = new TemporaryDirectory();
        string file = Path.Combine(directory.Path, "model.gguf");
        string receipt = Path.Combine(directory.Path, "receipt.json");
        await File.WriteAllTextAsync(file, "original");
        var time = File.GetLastWriteTimeUtc(file);
        var proof = MeasuredExportProof.Capture(file, "measured", new string('a', 64), null);
        Assert.NotNull(proof);
        await BenchmarkEvidenceService.AtomicWriteAsync(receipt, proof);
        Task<MeasuredExportProof?> Read(string contract = "measured") =>
            MeasuredExportProof.ReadAsync(receipt, file, contract, default);
        Assert.Equal(proof, await Read());
        Assert.Null(await Read("different-policy"));
        await BenchmarkEvidenceService.AtomicWriteAsync(receipt, proof with { ArtifactSha256 = new string('b', 64) });
        Assert.Null(await Read());
        await BenchmarkEvidenceService.AtomicWriteAsync(receipt, proof);
        await File.WriteAllTextAsync(file + ".new", "replaced");
        File.SetLastWriteTimeUtc(file + ".new", time);
        File.Move(file + ".new", file, true);
        Assert.Null(await Read());
    }

    private sealed class TemporaryDirectory : IDisposable
    {
        internal string Path { get; } = Directory.CreateTempSubdirectory().FullName;
        public void Dispose() => Directory.Delete(Path, true);
    }
}
