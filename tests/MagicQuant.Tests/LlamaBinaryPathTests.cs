using MQ.DB;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class LlamaBinaryPathTests
{
    [Fact]
    public void Benchmark_validation_requires_bench_and_perplexity_without_cli()
    {
        string? old = Cache.LlamaBin;
        var directory = Directory.CreateTempSubdirectory("mq-benchmark-tools-");
        try
        {
            Cache.LlamaBin = directory.FullName;
            var binaries = new LlamaBinaries(null);
            File.WriteAllText(binaries.Bench, string.Empty);
            Assert.Throws<FileNotFoundException>(binaries.ValidateBenchmarkTools);
            File.WriteAllText(binaries.Ppl, string.Empty);
            binaries.ValidateBenchmarkTools();
            Assert.Throws<FileNotFoundException>(binaries.Validate);
        }
        finally
        {
            Cache.LlamaBin = old;
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void Explicit_binary_directory_wins_and_checkout_root_is_a_real_fallback()
    {
        string? old = Cache.LlamaBin;
        try
        {
            string suffix = OperatingSystem.IsWindows() ? ".exe" : "";
            Cache.LlamaBin = Path.Combine(Path.GetTempPath(), "custom bin");
            Assert.Equal(Path.Combine(Cache.LlamaBin, "llama-bench" + suffix), new LlamaBinaries("ignored").Bench);
            Cache.LlamaBin = null;
            string root = Path.Combine(Path.GetTempPath(), "llama");
            Assert.Equal(Path.Combine(root, "build", "bin", "llama-cli" + suffix), new LlamaBinaries(root).Cli);
            Assert.Throws<InvalidOperationException>(() => new LlamaBinaries(null));
        }
        finally { Cache.LlamaBin = old; }
    }
}
