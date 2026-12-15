using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class BenchmarkContractTests
{
    [Fact]
    public void Ordinary_start_preserves_only_the_explicit_position_record()
    {
        var command = BenchmarkCommands.Perplexity("llama-perplexity", "/model.gguf",
            "/corpus.txt", true, 18, "", "/reference.bin", compareLogits: true);
        var environment = new Dictionary<string, string>
        {
            ["MQ_EVAL_POSITION_RECORD"] = "/fresh/positions",
            ["MQ_EVAL_OTHER"] = "untrusted",
            ["MQ_GRAFT_SELECTION"] = "/old/selection",
            ["MQ_GROUP_OVERRIDE"] = "untrusted",
        };
        var start = BenchmarkCommands.CreateOrdinaryStartInfo(command, environment);
        Assert.Equal("/fresh/positions", start.Environment["MQ_EVAL_POSITION_RECORD"]);
        Assert.DoesNotContain("MQ_EVAL_OTHER", start.Environment.Keys);
        Assert.DoesNotContain("MQ_GRAFT_SELECTION", start.Environment.Keys);
        Assert.DoesNotContain("MQ_GROUP_OVERRIDE", start.Environment.Keys);
        Assert.DoesNotContain("MQ_EVAL_POSITION_RECORD",
            BenchmarkCommands.CreateOrdinaryStartInfo(command, null).Environment.Keys);
    }

    [Fact]
    public async Task Lower_selected_pacing_changes_only_the_selected_route_identity()
    {
        string library = Path.GetTempFileName();
        try
        {
            await File.WriteAllTextAsync(library, "fixture");
            var hardware = new MagicQuant.Configuration.RuntimeHardwareConfig
            {
                BenchmarkPacedReadLibrary = library,
                BenchmarkSelectedPacedReadLibrary = library,
                BenchmarkPacedReadMib = 64,
            };
            var command = BenchmarkCommands.Perplexity("llama-perplexity", "/model.gguf",
                "/corpus.txt", true, 18, "", "/reference.bin", compareLogits: true);
            var inherited = new Dictionary<string, string>();
            var first = await BenchmarkCommands.ApplySelectedPacedLoadAsync(command, inherited, hardware, default);
            var ordinary = BenchmarkCommands.IdentifyOrdinaryRoute(command, [], hardware);
            hardware.BenchmarkSelectedPacedReadMib = 32;
            var lowered = new Dictionary<string, string>();
            var second = await BenchmarkCommands.ApplySelectedPacedLoadAsync(command, lowered, hardware, default);

            Assert.Equal("64", inherited["MQ_PACED_READ_MIB"]);
            Assert.Equal("32", lowered["MQ_PACED_READ_MIB"]);
            Assert.Equal(first.Arguments.ToArray(), second.Arguments.ToArray());
            Assert.NotEqual(SelectedTensorGraphBenchmark.IdentifyPortableSettings(first, inherited),
                SelectedTensorGraphBenchmark.IdentifyPortableSettings(second, lowered));
            Assert.Equal(ordinary, BenchmarkCommands.IdentifyOrdinaryRoute(command, [], hardware));
        }
        finally { File.Delete(library); }
    }

    [Fact]
    public void Paced_direct_io_is_explicit_and_has_distinct_evidence_identity()
    {
        string library = Path.GetTempFileName();
        try
        {
            var settings = new MagicQuant.Configuration.RuntimeHardwareConfig();
            var score = BenchmarkCommands.Perplexity("llama-perplexity", "/model.gguf", "corpus", true, 18, "").CreateStartInfo();
            Assert.False(BenchmarkCommands.ApplyPacedLoad(score, settings));
            Assert.Equal("route", BenchmarkCommands.WithLoadIdentity("route", settings));
            settings.BenchmarkPacedReadLibrary = library;
            settings.BenchmarkPacedReadMib = 64;
            string identity = BenchmarkCommands.WithLoadIdentity("route", settings);
            Assert.NotEqual("route", identity);
            Assert.True(BenchmarkCommands.ApplyPacedLoad(score, settings));
            Assert.Equal(new[] { "--load-mode", "dio", "--no-host" }, score.ArgumentList.TakeLast(3));
            Assert.Equal("/model.gguf", score.Environment["MQ_PACED_READ_FILE"]);
            Assert.Equal("64", score.Environment["MQ_PACED_READ_MIB"]);
            Assert.Equal(library, score.Environment["LD_PRELOAD"]);
            var corpus = new System.Diagnostics.ProcessStartInfo("python3");
            corpus.ArgumentList.Add("generate.py");
            Assert.False(BenchmarkCommands.ApplyPacedLoad(corpus, settings));
            Assert.Equal(new[] { "generate.py" }, corpus.ArgumentList);
            Assert.Throws<InvalidOperationException>(() =>
                BenchmarkCommands.ApplyPacedLoad(new System.Diagnostics.ProcessStartInfo("llama-perplexity"), settings));

            var bench = BenchmarkCommands.Bench("llama-bench", "/model.gguf", true, 18, "").CreateStartInfo();
            Assert.True(BenchmarkCommands.ApplyPacedLoad(bench, settings));
            Assert.Equal(new[] { "--load-mode", "dio", "--no-host", "1" }, bench.ArgumentList.TakeLast(4));
            File.WriteAllText(library, "different library bytes");
            Assert.NotEqual(identity, BenchmarkCommands.WithLoadIdentity("route", settings));
        }
        finally
        {
            File.Delete(library);
        }
    }

    [Fact]
    public void Automatic_Rocm_backend_requires_matching_replicated_faster_reference_and_candidate_profiles()
    {
        string digest = new('a', 64);
        var trials = new[] { "reference", "candidate" }.SelectMany(role => new[] { "a", "b" }
            .Select(sample => new RocmBackendPlanning.Trial(sample, role, digest, digest, 10, 8))).ToArray();
        var profile = new RocmBackendPlanning.Profile(1, "cohort", "rocblas", trials);
        Assert.Equal("rocblas", RocmBackendPlanning.Select("cohort", profile));
        Assert.Null(RocmBackendPlanning.Select("different", profile));
        Assert.Null(RocmBackendPlanning.Select("cohort", profile with { Trials = trials[..3] }));
        trials[0] = trials[0] with { AlternativeTrace = new string('b', 64) };
        Assert.Null(RocmBackendPlanning.Select("cohort", profile));
        trials[0] = trials[0] with { AlternativeTrace = digest, AlternativeSeconds = 9.9 };
        Assert.Null(RocmBackendPlanning.Select("cohort", profile));
    }

    [Fact]
    public void ExplicitRocmBlasOverridesUseSeparateExecutionIdentities()
    {
        const string original = "route";
        Assert.Equal(original, BenchmarkCommands.WithRocmBlasIdentity(original, null, null));
        var disabled = BenchmarkCommands.WithRocmBlasIdentity(original, "0", null);
        Assert.NotEqual(original, disabled);
        Assert.NotEqual(disabled, BenchmarkCommands.WithRocmBlasIdentity(original, "1", null));
        Assert.NotEqual(disabled, BenchmarkCommands.WithRocmBlasIdentity(original, "0", "0"));
    }

    [Fact]
    public void Rocm_uuid_binding_replaces_conflicting_ordinal_filters()
    {
        var start = new System.Diagnostics.ProcessStartInfo("llama-perplexity");
        start.Environment["ROCR_VISIBLE_DEVICES"] = "1";
        start.Environment["HIP_VISIBLE_DEVICES"] = "1";
        start.Environment["CUDA_VISIBLE_DEVICES"] = "1";
        start.Environment["GPU_DEVICE_ORDINAL"] = "1";

        BenchmarkCommands.PinRocmDevice(start, "GPU-1234567890abcdef");

        Assert.Equal("GPU-1234567890abcdef", start.Environment["ROCR_VISIBLE_DEVICES"]);
        Assert.DoesNotContain("HIP_VISIBLE_DEVICES", start.Environment.Keys);
        Assert.DoesNotContain("CUDA_VISIBLE_DEVICES", start.Environment.Keys);
        Assert.DoesNotContain("GPU_DEVICE_ORDINAL", start.Environment.Keys);
    }

    [Fact]
    public async Task Direct_digest_checks_full_length_and_handles_unaligned_eof()
    {
        if (!OperatingSystem.IsLinux())
            return;

        var directory = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(directory.FullName, "model.gguf");
            byte[] bytes = new byte[2 * 1024 * 1024 + 13];
            new Random(24).NextBytes(bytes);
            await File.WriteAllBytesAsync(path, bytes);
            Assert.Equal(System.Security.Cryptography.SHA256.HashData(bytes),
                await BenchmarkEvidenceService.HashDirectAsync(path, bytes.Length, 1024, default));
            Assert.Equal(System.Security.Cryptography.SHA256.HashData(bytes),
                await BenchmarkEvidenceService.HashDirectAsync(path, bytes.Length, null, default));
            await Assert.ThrowsAsync<IOException>(() =>
                BenchmarkEvidenceService.HashDirectAsync(path, bytes.Length + 1, 1024, default));
        }
        finally { directory.Delete(recursive: true); }
    }

    [Fact]
    public async Task Retained_authoritative_digest_rejects_same_size_change_with_restored_mtime()
    {
        if (!OperatingSystem.IsLinux())
            return;

        var directory = Directory.CreateTempSubdirectory();
        try
        {
            string source = Path.Combine(directory.FullName, "model.gguf");
            string receipt = Path.Combine(directory.FullName, "source-digest.json");
            await File.WriteAllTextAsync(source, "model-first");
            DateTime originalWriteTime = File.GetLastWriteTimeUtc(source);
            string first = await BenchmarkEvidenceService.HashAuthoritativeWithReceiptAsync(source, receipt, default);
            Assert.True(File.Exists(receipt));
            Assert.Equal(first, await BenchmarkEvidenceService.HashAuthoritativeWithReceiptAsync(source, receipt, default));

            await File.WriteAllTextAsync(source, "model-other");
            File.SetLastWriteTimeUtc(source, originalWriteTime);
            string changed = await BenchmarkEvidenceService.HashAuthoritativeWithReceiptAsync(source, receipt, default);
            Assert.NotEqual(first, changed);
            Assert.Equal(await BenchmarkEvidenceService.HashFileAsync(source), changed);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task Paced_digest_preserves_sha256_across_read_chunks()
    {
        byte[] bytes = new byte[2 * 1024 * 1024 + 13];
        new Random(19).NextBytes(bytes);
        using var source = new MemoryStream(bytes);
        byte[] actual = await BenchmarkEvidenceService.HashWithReadLimitAsync(source, 1024, CancellationToken.None);
        Assert.Equal(System.Security.Cryptography.SHA256.HashData(bytes), actual);
    }

    [Fact]
    public void Bounded_perplexity_passes_the_physical_chunk_limit()
    {
        var command = BenchmarkCommands.Perplexity("ppl", "model", "corpus", true, 6, "",
            maximumChunks: 1, contextLength: 256, fixedRoute: true);
        Assert.Equal(new[] { "-c", "256", "--file", "corpus", "-b", "128", "-ub", "64", "--parallel", "1",
            "--no-warmup", "-fa", "off", "--verbose", "--chunks", "1" }, command.Arguments.TakeLast(16));
    }

    [Fact]
    public void Offload_ceiling_only_reduces_proposals_and_changes_cache_identity()
    {
        Assert.Equal(42, BenchmarkService.ApplyOffloadCap(42, null));
        Assert.Equal(6, BenchmarkService.ApplyOffloadCap(42, 6));
        Assert.Equal(4, BenchmarkService.ApplyOffloadCap(4, 6));
        Assert.Equal(0, BenchmarkService.ApplyOffloadCap(0, 6));
        BenchmarkService.EnsureOffloadRequestWithinCap(6, 6);
        BenchmarkService.EnsureOffloadRequestWithinCap(7, null);
        Assert.Throws<InvalidOperationException>(() => BenchmarkService.EnsureOffloadRequestWithinCap(7, 6));
        Assert.Equal("policy", BenchmarkService.WithOffloadCapIdentity("policy", null));
        Assert.NotEqual(BenchmarkService.WithOffloadCapIdentity("policy", 6),
            BenchmarkService.WithOffloadCapIdentity("policy", 12));
    }

    [Fact]
    public void Cpu_and_gpu_benchmark_arguments_preserve_runtime_policy()
    {
        var cpu = BenchmarkCommands.Bench("bench", "/models/a b.gguf", false, 99, "");
        Assert.Equal(["-m", "/models/a b.gguf", "-p", "8", "-t", "16", "-ngl", "0", "-o", "md"], cpu.Arguments);
        var gpu = BenchmarkCommands.Perplexity("ppl", "model", "corpus", true, 32, " --tensor-split 19,23", "logits", true);
        Assert.Equal(["-m", "model", "-ngl", "32", "--tensor-split", "19,23", "-t", "4", "-c", "2048", "--file", "corpus", "--kl-divergence-base", "logits", "--kl-divergence"], gpu.Arguments);
        Assert.DoesNotContain("--kl-divergence", BenchmarkCommands.Perplexity("ppl", "model", "corpus", false, 32, "", "logits", false).Arguments);
    }

    [Fact]
    public void Explicit_lazy_mode_reaches_both_tools_and_has_a_separate_identity()
    {
        Assert.Equal(new[] { "--lazy-mode", "on" },
            BenchmarkCommands.Bench("bench", "model", true, 12, "", lazyMode: "on").Arguments.TakeLast(2));
        Assert.Equal(new[] { "--lazy-mode", "off" }, BenchmarkCommands.Perplexity(
            "ppl", "model", "corpus", true, 12, "", lazyMode: "off").Arguments.TakeLast(2));
        Assert.Equal("hardware", BenchmarkCommands.WithPlacementIdentity("hardware", null));
        Assert.NotEqual(BenchmarkCommands.WithPlacementIdentity("hardware", "on"),
            BenchmarkCommands.WithPlacementIdentity("hardware", "off"));
    }

    [Theory]
    [InlineData("Mean PPL(Q) : 12.024747 ± 1.122201\n1.58.645.111 I kl_divergence: 74.57 seconds per pass - ETA\nMean    KLD: 0.020754 ± 0.001336", 12.024747, 0.020754)]
    [InlineData("PPL = 12.5 +/- 0.2\nMean KLD: 1.2e-3", 12.5, 0.0012)]
    [InlineData("\u001b[32mMean PPL(Q) : 8.1 ± 0.1\u001b[0m\nKL-divergence = 0.02", 8.1, 0.02)]
    public void Parses_plain_and_ansi_scientific_notation_logs(string content, double ppl, double kld)
    {
        WithLog(content, path =>
        {
            var metrics = BenchmarkLogParser.ParsePerplexity(path, false);
            Assert.Equal(ppl, metrics.Ppl);
            Assert.Equal(kld, metrics.Kld);
        });
    }

    [Fact]
    public void Selected_ranking_uses_same_printed_kld_as_an_ordinary_exact_alias()
    {
        var trace = new GraphPositionTrace("coordinates", "trace", 15345, 0.0030592457024001397);
        WithLog("Mean PPL(Q) : 16.036924 ± 0.384436\nMean KLD: 0.003059 ± 0.000091", path =>
        {
            var selected = SelectedTensorGraphBenchmark.ReadOrdinaryPrecisionMetrics(path, trace);
            var ordinary = BenchmarkLogParser.ParsePerplexity(path, false);
            Assert.Equal(ordinary.Kld, selected.Kld);
            Assert.NotEqual(trace.MeanKld, selected.Kld!.Value);
            Assert.Throws<InvalidDataException>(() => SelectedTensorGraphBenchmark.ReadOrdinaryPrecisionMetrics(
                path, trace with { MeanKld = 0.004 }));
        });
    }

    [Fact]
    public void Parses_matched_reference_perplexity_from_comparison_summary()
    {
        WithLog("Mean PPL(Q) : 21.399351 ± 6.056812\nMean PPL(base) : 21.826269 ± 6.195995\nMean KLD: 0.002",
            path => Assert.Equal(21.826269, BenchmarkLogParser.ParsePerplexity(path, false).ReferencePpl));
    }

    [Fact]
    public void Missing_kld_is_allowed_only_for_native_reference_logs()
    {
        WithLog("PPL = 12.5 +/- 0.2", path =>
        {
            Assert.Null(BenchmarkLogParser.ParsePerplexity(path, true).Kld);
            Assert.Throws<InvalidOperationException>(() => BenchmarkLogParser.ParsePerplexity(path, false));
        });
        WithLog("process failed before measurement", path =>
            Assert.Throws<InvalidOperationException>(() => BenchmarkLogParser.ParsePerplexity(path, true)));
    }

    [Fact]
    public void Parses_benchmark_table_by_column_name()
    {
        WithLog("| test | backend | t/s | ngl |\n|---|---|---|---|\n| pp8 | CPU | 123.45 ± 0.1 | 0 |", path =>
        {
            var metrics = BenchmarkLogParser.ParseLlamaBench(path);
            Assert.Equal(123.45, metrics.Tps);
            Assert.Equal("CPU", metrics.Backend);
            Assert.Equal("pp8", metrics.Test);
        });
    }

    private static void WithLog(string text, Action<string> test)
    {
        string path = Path.GetTempFileName();
        try { File.WriteAllText(path, text); test(path); }
        finally { File.Delete(path); }
    }
}
