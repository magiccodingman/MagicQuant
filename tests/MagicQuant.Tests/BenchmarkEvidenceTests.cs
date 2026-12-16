using System.Text.Json;
using MagicQuant.Services;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using Microsoft.EntityFrameworkCore;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Xunit;

namespace MagicQuant.Tests;

public sealed class BenchmarkEvidenceTests
{
    [Fact]
    public async Task Reference_digest_receipt_rechecks_same_length_edits_with_restored_mtime()
    {
        if (!OperatingSystem.IsLinux())
            return;
        var directory = Directory.CreateTempSubdirectory("mq-retained-reference-");
        string path = Path.Combine(directory.FullName, "reference.bin");
        string receipt = path + ".digest.json";
        bool previous = Config.Current.Hardware.RetainBenchmarkReferenceDigests;
        try
        {
            await File.WriteAllTextAsync(path, "first");
            Config.Current.Hardware.RetainBenchmarkReferenceDigests = false;
            string original = await BenchmarkEvidenceService.HashReferenceLogitsAsync(path, default);
            Assert.False(File.Exists(receipt));
            Config.Current.Hardware.RetainBenchmarkReferenceDigests = true;
            Assert.Equal(original, await BenchmarkEvidenceService.HashReferenceLogitsAsync(path, default));
            Assert.True(File.Exists(receipt));
            DateTime modified = File.GetLastWriteTimeUtc(path);
            await File.WriteAllTextAsync(path, "other");
            File.SetLastWriteTimeUtc(path, modified);
            Assert.NotEqual(original, await BenchmarkEvidenceService.HashReferenceLogitsAsync(path, default));
        }
        finally
        {
            Config.Current.Hardware.RetainBenchmarkReferenceDigests = previous;
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task Interrupted_native_reference_reuses_only_matching_completed_domain()
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        try
        {
            const string domain = "general";
            string log = Path.Combine(root, "perplexity_general.log");
            string logits = Path.Combine(root, "kld_logits_general.bin");
            var definition = new BenchmarkDomainEvidence { ReferenceDefinitionHash = "route" };
            var manifest = new BenchmarkEvidenceManifest { Domains = new() { [domain] = definition } };
            await File.WriteAllTextAsync(log, "Final estimate: PPL = 7.1844");
            await File.WriteAllTextAsync(logits, "completed native logits");

            Task<bool> Recover(int layers, int gpu) => BenchmarkEvidenceService.CanResumeReferenceDomainAsync(
                definition, root, domain, log, layers, [gpu], CancellationToken.None);

            await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(manifest, root, domain,
                offloadLayers: 18, deviceIndices: [1]);
            Assert.False(await Recover(18, 1));
            await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(manifest, root, domain,
                offloadLayers: 18, deviceIndices: [1], completedLog: log);
            Assert.True(await Recover(18, 1));
            Assert.False(await Recover(12, 1));
            Assert.False(await Recover(18, 0));
            await File.AppendAllTextAsync(logits, "partial rewrite");
            Assert.False(await Recover(18, 1));
            await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(manifest, root, domain,
                offloadLayers: 18, deviceIndices: [1], completedLog: log);
            await File.AppendAllTextAsync(log, "changed log");
            Assert.False(await Recover(18, 1));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Retained_log_rejects_a_score_misread_from_verbose_timing()
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        try
        {
            const string logName = "perplexity_general.log";
            File.WriteAllText(Path.Combine(root, logName),
                "Mean PPL(Q): 12.02 +/- 1.1\n1.58.645.111 I kl_divergence: 74.57 seconds per pass\nMean KLD: 0.020754");
            var metrics = new BenchmarkResult
            {
                Perplexity = new() { ["general"] = new() { LogPath = logName, Ppl = 12.02, Kld = 74.57 } },
            };
            Assert.False(BenchmarkEvidenceService.HasConsistentRetainedKld(metrics, root, ["general"]));
            metrics.Perplexity["general"].Kld = 0.020754;
            Assert.True(BenchmarkEvidenceService.HasConsistentRetainedKld(metrics, root, ["general"]));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData("discovered", false, null)]
    [InlineData("undiscovered", false, "prior")]
    [InlineData("discovered", true, "prior")]
    public void Live_selection_uses_current_routing_when_available(string plan, bool diagnostic, string? expected)
    {
        Assert.Equal(expected, BenchmarkEvidenceService.SelectRecordedExecutionPolicy("prior", plan, diagnostic));
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task Resource_aware_reuse_requires_a_verified_preservation_receipt(bool isolation, bool selection)
    {
        var previous = Config.Current;
        var config = MagicQuantYamlConfig.CreateDefault();
        config.Source.FreezeTensorNames = ["some.weight"];
        config.IsolationPruning.ExcludeExactSourceComponentFromSizeRatios = isolation;
        config.CandidateSelection.ExcludeExactSourceComponentFromNearBaselineGrowth = selection;
        Config.Load(config);
        try
        {
            using var fixture = await EvidenceFixture.CreateAsync();
            var measurement = await fixture.WriteMeasurementAsync();
            Assert.NotNull(await fixture.ReadAsync());
            string identity = measurement.Evidence!.IdentityHash;
            Assert.False(await BenchmarkEvidenceService.IsCurrentAsync(fixture.Quant, identity));
            using (BenchmarkEvidenceService.BeginRecordedDiagnosticRead())
                Assert.True(await BenchmarkEvidenceService.IsCurrentAsync(fixture.Quant, identity));

            var service = new BenchmarkService(new PythonManager(fixture.Root));
            Assert.False(await service.TryReuseExistingBenchmarksAsync(
                fixture.Quant, string.Empty, fixture.CandidateDir, fixture.LogitsDir, ["general"]));

            var receipt = new SourcePreservationResourceReceipt(1, identity, measurement.Evidence.ModelSha256,
                (long)measurement.ModelSizeBytes!.Value, 1, null, null);
            await BenchmarkEvidenceService.AtomicWriteAsync(
                Path.Combine(fixture.CandidateDir, SourcePreservationResourceReceipt.FileName), receipt, CancellationToken.None);
            Assert.True(await BenchmarkEvidenceService.IsCurrentAsync(fixture.Quant, identity));
        }
        finally
        {
            Config.Load(previous);
        }
    }

    [Fact]
    public void Equivalent_standalone_reuses_only_matching_live_evaluation_evidence()
    {
        string digest = new('a', 64);
        var source = new BenchmarkEvidenceManifest
        {
            RecipeHash = digest, ModelSha256 = digest, CompareLogits = true, ImatrixApplied = true,
            ExecutionPolicyHash = "same-live-route",
            Domains = { ["general"] = new() { CorpusSha256 = "corpus", ReferenceLogitsSha256 = "reference" } },
        };
        source.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(source);
        BenchmarkEvidenceManifest Target() => new()
        {
            RecipeHash = new string('b', 64), CompareLogits = true, ImatrixApplied = true,
            ExecutionPolicyHash = "same-live-route",
            Domains = { ["general"] = new() { CorpusSha256 = "corpus", ReferenceLogitsSha256 = "reference" } },
        };

        var target = Target();
        Assert.True(BenchmarkEvidenceService.TryBindEquivalentStandalone(source, target));
        Assert.Equal(new string('b', 64), target.RecipeHash);
        Assert.Equal(source.IdentityHash, target.EquivalentSourceEvidenceHash);
        Assert.Equal(digest, target.ModelSha256);

        target = Target();
        target.ExecutionPolicyHash = "different-live-route";
        Assert.False(BenchmarkEvidenceService.TryBindEquivalentStandalone(source, target));

        target = Target();
        target.Domains["general"].ReferenceLogitsSha256 = "different-reference";
        Assert.False(BenchmarkEvidenceService.TryBindEquivalentStandalone(source, target));

        target = Target();
        target.ImatrixApplied = false;
        Assert.False(BenchmarkEvidenceService.TryBindEquivalentStandalone(source, target));
    }

    [Fact]
    public void Graph_measurement_never_matches_ordinary_or_another_observation()
    {
        string hash = new('a', 64);
        var ordinary = new BenchmarkEvidenceManifest { RecipeHash = hash, ModelSha256 = hash, CompareLogits = true };
        ordinary.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(ordinary);
        var graph = new BenchmarkEvidenceManifest
        {
            RecipeHash = hash,
            CompareLogits = true,
            SelectedGraph = new(hash, new string('b', 64), Guid.NewGuid(), 100),
        };
        graph.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(graph);
        Assert.True(BenchmarkEvidenceService.IsCompatible(graph, graph));
        Assert.False(BenchmarkEvidenceService.IsCompatible(graph, ordinary));
        Assert.False(BenchmarkEvidenceService.IsCompatible(ordinary, graph));
        graph.SelectedGraph = graph.SelectedGraph with { ObservationId = Guid.NewGuid() };
        Assert.False(BenchmarkEvidenceService.IsCompatible(graph, graph));
        graph.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(graph);
        graph.ModelSha256 = hash;
        Assert.False(BenchmarkEvidenceService.HasValidArtifactIdentity(graph));
    }

    [Fact]
    public void Qualified_route_uses_observed_loader_offload()
    {
        Assert.Equal(4, BenchmarkLogParser.ReadActualOffloadLayers(["load_tensors: offloaded 4/42 layers to GPU"]));
        Assert.Null(BenchmarkLogParser.ReadActualOffloadLayers(["command requested -ngl 4"]));
        Assert.Null(BenchmarkLogParser.ReadActualOffloadLayers(
            ["load_tensors: offloaded 4/42 layers to GPU", "load_tensors: offloaded 3/42 layers to GPU"]));
    }

    [Fact]
    public async Task Qualified_reference_requires_recorded_gpu_and_offload_route()
    {
        using var f = await EvidenceFixture.CreateAsync();
        var candidate = await BenchmarkEvidenceService.CreateAsync(
            f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, ["general"]);
        await Assert.ThrowsAsync<InvalidDataException>(() => BenchmarkEvidenceService.ReadQualifiedReferenceOffloadAsync(
            candidate, f.LogitsDir, "general", 0, CancellationToken.None));

        var native = await BenchmarkEvidenceService.CreateAsync(
            f.NativeQuant, f.NativePath, f.NativeDir, f.LogitsDir, ["general"], saveLogits: true);
        await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(native, f.LogitsDir, "general",
            offloadLayers: 4, deviceIndices: [0]);
        Assert.Equal(4, await BenchmarkEvidenceService.ReadQualifiedReferenceOffloadAsync(
            candidate, f.LogitsDir, "general", 0, CancellationToken.None));
        await Assert.ThrowsAsync<InvalidDataException>(() => BenchmarkEvidenceService.ReadQualifiedReferenceOffloadAsync(
            candidate, f.LogitsDir, "general", 1, CancellationToken.None));
    }

    [Fact]
    public async Task Normalized_recipe_is_required_when_revalidating_measurement_inputs()
    {
        using var f = await EvidenceFixture.CreateAsync();
        string payloadIdentity = new('a', 64);
        string recipeIdentity = new('b', 64);
        string[] domains = ["general"];
        var evidence = await BenchmarkEvidenceService.CreateAsync(
            f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, domains,
            qualifiedPayloadIdentity: payloadIdentity, normalizedRecipeIdentity: recipeIdentity);

        await BenchmarkEvidenceService.ValidateExecutionInputsAsync(
            evidence, f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, domains, null,
            CancellationToken.None, recipeIdentity);
        await Assert.ThrowsAsync<InvalidOperationException>(() => BenchmarkEvidenceService.ValidateExecutionInputsAsync(
            evidence, f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, domains, null,
            CancellationToken.None, new string('c', 64)));
        await Assert.ThrowsAsync<InvalidOperationException>(() => BenchmarkEvidenceService.ValidateExecutionInputsAsync(
            evidence, f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, domains, null,
            CancellationToken.None));
    }

    [Fact]
    public async Task Identical_definition_reuses_after_transient_gguf_is_removed()
    {
        using var f = await EvidenceFixture.CreateAsync();
        var written = await f.WriteMeasurementAsync();
        File.Delete(f.CandidatePath);
        var reused = await f.ReadAsync();
        Assert.NotNull(reused);
        Assert.Equal(written.Evidence!.IdentityHash, reused.Evidence!.IdentityHash);
        Assert.Equal(0.02, reused.Perplexity["general"].Kld);
    }

    [Fact]
    public async Task Anchor_changes_derived_context_while_unchanged_physical_inputs_stay_reusable()
    {
        var previous = Config.Current;
        try
        {
            Config.Load(MagicQuantYamlConfig.CreateDefault());
            using var fixture = await EvidenceFixture.CreateAsync();
            await fixture.WriteMeasurementAsync();
            var defaultContext = CombinationDatabasePathService.GetFileName();

            var alternate = MagicQuantYamlConfig.CreateDefault();
            alternate.Discovery.AnchorBaseline = "Q4_0";
            Config.Load(alternate);
            Assert.EndsWith("_anchor-Q4_0.duckdb", CombinationDatabasePathService.GetFileName());
            Assert.NotEqual(defaultContext, CombinationDatabasePathService.GetFileName());
            Assert.NotNull(await fixture.ReadAsync());

            alternate.Source.FreezeFormats = ["NVFP4"];
            Assert.Null(await fixture.ReadAsync());
            alternate.Source.FreezeFormats.Clear();
            Assert.NotNull(await fixture.ReadAsync());
            alternate.Source.FreezeTensorNames = ["per_layer_token_embd.weight"];
            Assert.Null(await fixture.ReadAsync());
        }
        finally { Config.Load(previous); }
    }

    [Theory]
    [InlineData("recipe")]
    [InlineData("imatrix")]
    [InlineData("source")]
    [InlineData("evaluator")]
    [InlineData("library")]
    [InlineData("corpus")]
    [InlineData("reference")]
    [InlineData("budget")]
    [InlineData("topology")]
    public async Task Changed_inputs_cannot_relabel_old_disk_metrics(string changed)
    {
        using var f = await EvidenceFixture.CreateAsync();
        var written = await f.WriteMeasurementAsync();
        var quant = f.Quant;
        int budget = BenchmarkEvidenceService.DefaultTokenTarget;
        bool independent = true;
        switch (changed)
        {
            case "recipe": quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q5_K); break;
            case "imatrix": await f.ActivateImatrixAsync("new calibration"); break;
            case "source": await EvidenceFixture.ReplaceAsync(f.NativePath, "other native model"); break;
            case "evaluator": await EvidenceFixture.ReplaceAsync(f.PplExecutable, "other evaluator"); break;
            case "library": await File.WriteAllTextAsync(Path.Combine(f.BinDir, "libggml-test.so"), "new kernel"); break;
            case "corpus": await EvidenceFixture.ReplaceAsync(f.CorpusPath, "other corpus"); break;
            case "reference": await EvidenceFixture.ReplaceAsync(f.ReferencePath, "other serialized logits"); break;
            case "budget": budget = 8192; break;
            case "topology": independent = false; break;
        }
        Assert.Null(await BenchmarkEvidenceService.TryReadCompatibleResultAsync(quant, string.Empty,
            f.CandidateDir, f.LogitsDir, ["general"], budget, allowIndependentGpuTopology: independent));
        var unchanged = JsonSerializer.Deserialize<BenchmarkResult>(await File.ReadAllTextAsync(f.MetricsPath));
        Assert.Equal(written.Evidence!.IdentityHash, unchanged!.Evidence!.IdentityHash);
    }

    [Fact]
    public async Task Materialized_output_is_content_checked_even_when_byte_length_matches()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await f.WriteMeasurementAsync();
        long size = new FileInfo(f.CandidatePath).Length;
        await EvidenceFixture.ReplaceAsync(f.CandidatePath, new string('z', checked((int)size)));
        Assert.Equal(size, new FileInfo(f.CandidatePath).Length);
        Assert.Null(await f.ReadAsync(f.CandidatePath));
    }

    [Fact]
    public async Task Legacy_json_and_untagged_logs_never_become_current_evidence()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await File.WriteAllTextAsync(f.MetricsPath,
            "{\"ModelSizeBytes\":100,\"Perplexity\":{\"general\":{\"Ppl\":5,\"PplError\":0.1,\"Kld\":0.02}}}");
        await File.WriteAllTextAsync(Path.Combine(f.CandidateDir, "perplexity_general.log"),
            "PPL = 5 +/- 0.1\nMean KLD: 0.02");
        Assert.Null(await f.ReadAsync());
        File.Delete(f.MetricsPath);
        Assert.Null(await f.ReadAsync());
    }

    [Fact]
    public async Task Native_reference_without_a_matching_content_sidecar_is_not_reusable()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await f.WriteMeasurementAsync();
        File.Delete(Path.Combine(f.LogitsDir, "kld_logits_general.evidence.json"));
        Assert.Null(await f.ReadAsync());
        await Assert.ThrowsAsync<InvalidOperationException>(() => BenchmarkEvidenceService.CreateAsync(
            f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, ["general"]));
    }

    [Fact]
    public async Task Native_producer_can_regenerate_identity_for_legacy_or_missing_reference()
    {
        using var f = await EvidenceFixture.CreateAsync();
        File.Delete(Path.Combine(f.LogitsDir, "kld_logits_general.evidence.json"));
        File.Delete(f.ReferencePath);
        // Identity creation for saveLogits does not need the very artifact it must repair.
        var native = await BenchmarkEvidenceService.CreateAsync(f.NativeQuant, f.NativePath,
            f.NativeDir, f.LogitsDir, ["general"], saveLogits: true);
        await File.WriteAllTextAsync(f.ReferencePath, "regenerated logits");
        await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(native, f.LogitsDir, "general");
        await f.WriteMeasurementAsync();
        Assert.NotNull(await f.ReadAsync());
    }

    [Fact]
    public async Task Frozen_text_overrides_are_exact_inputs_and_do_not_replace_discovery_corpus()
    {
        using var f = await EvidenceFixture.CreateAsync();
        string before = await File.ReadAllTextAsync(f.CorpusPath);
        string holdout = Path.Combine(f.Root, "holdout.txt");
        await File.WriteAllTextAsync(holdout, "frozen held-out documents");
        var overrides = new Dictionary<string, string> { ["general"] = holdout };
        var native = await BenchmarkEvidenceService.CreateAsync(f.NativeQuant, f.NativePath,
            f.NativeDir, f.LogitsDir, ["general"], saveLogits: true, corpusOverrides: overrides);
        await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(native, f.LogitsDir, "general");
        var identity = await BenchmarkEvidenceService.CreateAsync(f.Quant, f.CandidatePath,
            f.CandidateDir, f.LogitsDir, ["general"], corpusOverrides: overrides);
        Assert.Equal(await BenchmarkEvidenceService.HashFileAsync(holdout), identity.Domains["general"].CorpusSha256);
        Assert.Equal(before, await File.ReadAllTextAsync(f.CorpusPath));
        await Assert.ThrowsAsync<InvalidOperationException>(() => BenchmarkEvidenceService.CreateAsync(
            f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, ["general"]));
        Assert.Throws<ArgumentException>(() => BenchmarkEvidenceService.ResolveCorpusPath(f.CandidateDir,
            "general", new Dictionary<string, string> { ["typo"] = holdout }));
    }

    [Fact]
    public async Task In_process_imatrix_replacement_refreshes_previously_cached_identity()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await f.ActivateImatrixAsync("calibration-A");
        string? first = await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync();
        await EvidenceFixture.ReplaceAsync(Cache.ActiveImatrixPath!, "calibration-B");
        string? second = await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync();
        Assert.NotEqual(first, second);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Archive_copies_only_the_footprint_for_the_archived_measurement(bool matching)
    {
        using var fixture = await EvidenceFixture.CreateAsync();
        var measurement = await fixture.WriteMeasurementAsync();
        var evidence = measurement.Evidence!;
        var receipt = new SourcePreservationResourceReceipt(1, evidence.IdentityHash,
            matching ? evidence.ModelSha256 : new string('f', 64),
            (long)measurement.ModelSizeBytes!.Value, 1, null, null);
        await BenchmarkEvidenceService.AtomicWriteAsync(
            Path.Combine(fixture.CandidateDir, SourcePreservationResourceReceipt.FileName), receipt);
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(fixture.CandidateDir);
        string archive = Assert.Single(Directory.GetDirectories(Path.Combine(fixture.CandidateDir, "history")));
        Assert.Equal(matching ? receipt : null,
            await SourcePreservationResourceReceipt.TryReadAsync(archive, measurement, CancellationToken.None));
        Assert.Equal(matching, File.Exists(Path.Combine(archive, SourcePreservationResourceReceipt.FileName)));
    }

    [Fact]
    public async Task Archive_preserves_old_measurement_and_logs_idempotently()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await f.WriteMeasurementAsync();
        string old = await File.ReadAllTextAsync(f.MetricsPath);
        await File.WriteAllTextAsync(Path.Combine(f.CandidateDir, "perplexity_general.log"), "old raw log");
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(f.CandidateDir);
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(f.CandidateDir);
        string archive = Assert.Single(Directory.GetDirectories(Path.Combine(f.CandidateDir, "history")));
        Assert.Equal(old, await File.ReadAllTextAsync(Path.Combine(archive, "bench_metrics.json")));
        Assert.Equal("old raw log", await File.ReadAllTextAsync(Path.Combine(archive, "perplexity_general.log")));
    }

    [Fact]
    public async Task Scalar_contract_accepts_exact_zero_and_rejects_nonfinite_or_negative_values()
    {
        using var f = await EvidenceFixture.CreateAsync();
        var result = await f.WriteMeasurementAsync();
        result.Perplexity["general"].Kld = 0;
        Assert.True(BenchmarkEvidenceService.HasValidMetrics(result, ["general"], true));
        foreach (double invalid in new[] { -0.001, double.NaN, double.PositiveInfinity })
        {
            result.Perplexity["general"].Kld = invalid;
            Assert.False(BenchmarkEvidenceService.HasValidMetrics(result, ["general"], true));
        }
        result.Perplexity["general"].Kld = 0;
        result.Perplexity["general"].Ppl = double.NaN;
        Assert.False(BenchmarkEvidenceService.HasValidMetrics(result, ["general"], true));
    }

    [Fact]
    public async Task Recorded_evidence_read_does_not_require_rediscovering_execution_hardware()
    {
        var previous = Cache.SysInfo;
        try
        {
            Cache.SysInfo = new SystemInfo { ThreadCount = 12, RamGb = 32 };
            using var f = await EvidenceFixture.CreateAsync();
            var measured = await f.WriteMeasurementAsync();
            Cache.SysInfo = null; // validate-predictions does not run hardware/plan discovery.
            Assert.True(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence!.IdentityHash));
            // A request to run again still needs the current policy and reference to match.
            Assert.Null(await f.ReadAsync());
            await EvidenceFixture.ReplaceAsync(f.CorpusPath, "changed source text");
            Assert.False(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence.IdentityHash));
        }
        finally { Cache.SysInfo = previous; }
    }

    [Fact]
    public async Task Hash_only_imatrix_context_selects_recorded_evidence_but_cannot_create_a_measurement()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await f.ActivateImatrixAsync("calibration for read-only diagnosis");
        var measured = await f.WriteMeasurementAsync();
        string? identity = Cache.ActiveImatrixIdentityHash;
        Cache.ActiveImatrixPath = null;
        Assert.Equal(identity, await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync());
        Assert.False(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence!.IdentityHash));
        using (BenchmarkEvidenceService.BeginRecordedDiagnosticRead())
            Assert.True(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence.IdentityHash));
        Assert.False(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence.IdentityHash));
        Assert.Null(await f.ReadAsync());
        await Assert.ThrowsAsync<InvalidOperationException>(() => BenchmarkEvidenceService.CreateAsync(
            f.Quant, f.CandidatePath, f.CandidateDir, f.LogitsDir, ["general"]));
    }

    [Fact]
    public async Task Live_reads_reject_changed_imatrix_application_even_when_artifact_hash_is_unchanged()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await f.ActivateImatrixAsync("same calibration bytes");
        var measured = await f.WriteMeasurementAsync();
        Cache.UseImatrix = false;
        Assert.False(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence!.IdentityHash));
        using (BenchmarkEvidenceService.BeginRecordedDiagnosticRead())
            Assert.True(await BenchmarkEvidenceService.IsCurrentAsync(f.Quant, measured.Evidence.IdentityHash));
    }

    [Fact]
    public async Task Native_carrier_comparison_has_quantizer_and_reference_identity_and_requires_kld()
    {
        using var f = await EvidenceFixture.CreateAsync();
        var compared = await BenchmarkEvidenceService.CreateAsync(f.NativeQuant, f.CandidatePath,
            f.CandidateDir, f.LogitsDir, ["general"], saveLogits: false);
        Assert.True(compared.CompareLogits);
        Assert.NotNull(compared.Domains["general"].ReferenceLogitsSha256);
        Assert.True(BenchmarkEvidenceService.RequiresComparison(f.NativeQuant, f.LogitsDir, false));
        Assert.False(BenchmarkEvidenceService.RequiresComparison(f.NativeQuant, f.LogitsDir, true));
        string quantizer = Path.Combine(f.BinDir, "llama-quantize" + (OperatingSystem.IsWindows() ? ".exe" : ""));
        await EvidenceFixture.ReplaceAsync(quantizer, "changed quantizer even for a native-base clone");
        var changed = await BenchmarkEvidenceService.CreateAsync(f.NativeQuant, f.CandidatePath,
            f.CandidateDir, f.LogitsDir, ["general"], saveLogits: false);
        Assert.NotEqual(compared.RecipeHash, changed.RecipeHash);
        await Assert.ThrowsAsync<InvalidOperationException>(() => BenchmarkEvidenceService.CreateAsync(
            f.NativeQuant, f.CandidatePath, f.CandidateDir, f.LogitsDir, ["general"], saveLogits: true));
    }

    [Fact]
    public async Task Native_repair_preserves_compact_evidence_and_prior_history_outside_deleted_directory()
    {
        using var f = await EvidenceFixture.CreateAsync();
        var native = new BenchmarkResult
        {
            Evidence = await BenchmarkEvidenceService.CreateAsync(f.NativeQuant, f.NativePath,
                f.NativeDir, f.LogitsDir, ["general"], saveLogits: true),
            ModelSizeBytes = (ulong)new FileInfo(f.NativePath).Length,
            Perplexity = new() { ["general"] = new PplMetrics { Ppl = 5, PplError = 0.1 } }
        };
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(f.NativeDir, "bench_metrics.json"), native);
        await File.WriteAllTextAsync(Path.Combine(f.NativeDir, "perplexity_general.log"), "native measurement log");
        await BenchmarkEvidenceService.ArchiveExistingMetricsAsync(f.NativeDir);
        await BenchmarkEvidenceService.ArchiveForNativeRepairAsync(f.NativeDir);
        Directory.Delete(f.NativeDir, recursive: true);
        string archive = Path.Combine(f.Paths.BenchDir, "_evidence_history", "native-repair", "BF16");
        Assert.NotEmpty(Directory.GetFiles(archive, "bench_metrics.json", SearchOption.AllDirectories));
        Assert.NotEmpty(Directory.GetFiles(archive, "perplexity_general.log", SearchOption.AllDirectories));
        Assert.NotEmpty(Directory.GetFiles(archive, "kld_logits_general.evidence.json", SearchOption.AllDirectories));
        Assert.Empty(Directory.GetFiles(archive, "*.bin", SearchOption.AllDirectories));
        Assert.NotEmpty(Directory.GetDirectories(archive, "prior-history-*"));
    }

    [Fact]
    public void Equivalent_recipe_proof_requires_full_map_and_base_argument_equality()
    {
        var a = new Dictionary<string, string> { ["tensor1"] = "Q4_K", ["tensor2"] = "Q8_0" };
        var b = new Dictionary<string, string> { ["tensor2"] = "Q8_0", ["tensor1"] = "Q4_K" };
        Assert.True(QuantizationService.EquivalentConcreteRecipes("Q4_K_M", a, "Q4_K_M", b));
        Assert.False(QuantizationService.EquivalentConcreteRecipes("Q4_K_M", a, "Q5_K_M", b));
        b["tensor2"] = "Q6_K";
        Assert.False(QuantizationService.EquivalentConcreteRecipes("Q4_K_M", a, "Q4_K_M", b));
        b.Remove("tensor2");
        Assert.False(QuantizationService.EquivalentConcreteRecipes("Q4_K_M", a, "Q4_K_M", b));
    }

    [Fact]
    public async Task Overlapping_benchmark_workers_share_a_placeholder_for_the_same_identity()
    {
        using var fixture = await EvidenceFixture.CreateAsync();
        await using var db = new MagicQuantContext();
        var family = new ArchitectureFamily { NormalizedName = "benchmark-placeholder", DisplayName = "fixture" };
        var model = new AiModelHash { UniqueHash = Cache.CurrentModelId };
        db.AddRange(family, model);
        await db.SaveChangesAsync();
        var profile = new TensorGroupProfile { ArchitectureFamilyId = family.Id, FingerprintHash = "profile", SnapshotJson = "{}" };
        var combo = new TensorCombo((TensorConfig)fixture.Quant);
        var matrix = new ImatrixDefinition { AiModelHashId = model.Id, IdentityHash = "matrix", SourceKind = "test" };
        db.AddRange(profile, combo, matrix);
        await db.SaveChangesAsync();

        var start = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var workers = Enumerable.Range(0, 4).Select(_ => Task.Run(async () =>
        {
            await using var worker = new MagicQuantContext();
            await start.Task;
            return await BenchmarkService.EnsureBenchmarkPlaceholderAsync(worker, family.Id, profile.Id,
                model.Id, matrix.Id, combo.Id, CancellationToken.None);
        })).ToArray();
        start.SetResult();
        var ids = await Task.WhenAll(workers);

        Guid id = Assert.Single(ids.Distinct());
        Assert.Equal(id, (await db.AiBenchmarks.SingleAsync()).Id);
    }

    [Fact]
    public async Task Snapshot_queries_require_exact_imatrix_and_current_evidence()
    {
        using var f = await EvidenceFixture.CreateAsync();
        await using var db = new MagicQuantContext();
        var family = new ArchitectureFamily { NormalizedName = "evidence-fixture", DisplayName = "fixture" };
        var model = new AiModelHash { UniqueHash = Cache.CurrentModelId };
        db.AddRange(family, model);
        await db.SaveChangesAsync();
        var profile = new TensorGroupProfile { ArchitectureFamilyId = family.Id, FingerprintHash = "profile", SnapshotJson = "{}" };
        var combo = new TensorCombo((TensorConfig)f.Quant);
        db.AddRange(profile, combo);
        await db.SaveChangesAsync();
        Cache.CurrentArchitectureFamilyId = family.Id;
        Cache.CurrentTensorGroupProfileId = profile.Id;

        async Task<BenchmarkResult> AddAsync(string? matrix, double kld)
        {
            if (matrix == null) f.DisableImatrix();
            else await f.ActivateImatrixAsync(matrix);
            int? matrixId = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, model.Id, true);
            var result = await f.WriteMeasurementAsync(kld);
            var row = new AiBenchmark
            {
                ArchitectureFamilyId = family.Id, TensorGroupProfileId = profile.Id, AiModelHashId = model.Id,
                TensorComboId = combo.Id, ImatrixDefinitionId = matrixId, SizeBytes = result.ModelSizeBytes!.Value,
                EvidenceIdentityHash = result.Evidence!.IdentityHash
            };
            row.CategorBenchmarks.Add(new CategoryBenchmark { AiBenchmarkId = row.Id,
                Category = (byte)BenchmarkCategory.General, Kld = kld, Ppl = 5, PplError = 0.1 });
            db.Add(row);
            await db.SaveChangesAsync();
            return result;
        }

        var off = await AddAsync(null, 0.1);
        var a = await AddAsync("A", 0.2);
        var b = await AddAsync("B", 0.3);
        var repository = new HybridBenchmarkRepository();
        foreach (var item in new[] { (Matrix: (string?)null, Result: off), (Matrix: (string?)"A", Result: a), (Matrix: (string?)"B", Result: b) })
        {
            if (item.Matrix == null) f.DisableImatrix(); else await f.ActivateImatrixAsync(item.Matrix);
            await BenchmarkEvidenceService.AtomicWriteAsync(f.MetricsPath, item.Result);
            var snapshot = await repository.LoadBenchmarkSnapshotAsync((TensorConfig)f.Quant);
            Assert.NotNull(snapshot);
            Assert.Equal(item.Result.Perplexity["general"].Kld, snapshot.Kld);
            Assert.Equal(item.Result.Evidence!.IdentityHash, snapshot.EvidenceIdentityHash);
            Assert.Single(await repository.LoadAllBenchmarkSnapshotsForCurrentContextAsync());
        }
        await f.ActivateImatrixAsync("C-no-row");
        Assert.Null(await repository.LoadBenchmarkSnapshotAsync((TensorConfig)f.Quant));
        Assert.Empty(await repository.LoadAllBenchmarkSnapshotsForCurrentContextAsync());

        f.DisableImatrix();
        var legacy = await db.AiBenchmarks.FirstAsync(x => x.ImatrixDefinitionId == null);
        legacy.EvidenceIdentityHash = null;
        await db.SaveChangesAsync();
        await BenchmarkEvidenceService.AtomicWriteAsync(f.MetricsPath, off);
        Assert.Null(await repository.LoadBenchmarkSnapshotAsync((TensorConfig)f.Quant));
    }
}

internal sealed class EvidenceFixture : IDisposable
{
    private readonly string? _oldDirectory = Cache.MagicQuantDirectory, _oldModelDirectory = Cache.ModelDirectory,
        _oldModelWork = Cache.ModelMagicQuantDirectory, _oldLlamaBin = Cache.LlamaBin,
        _oldImatrixPath = Cache.ActiveImatrixPath, _oldImatrixHash = Cache.ActiveImatrixIdentityHash;
    private readonly string _oldModelId = Cache.CurrentModelId;
    private readonly bool _oldAvailable = Cache.IsImatrixAvailable, _oldUse = Cache.UseImatrix;
    private readonly Cache.MainTorchType? _oldTorchType = Cache.TorchType;
    private readonly int? _oldFamily = Cache.CurrentArchitectureFamilyId, _oldProfile = Cache.CurrentTensorGroupProfileId;
    public string Root { get; } = Path.Combine(Path.GetTempPath(), "mq-evidence-" + Guid.NewGuid().ToString("N"));
    public ModelArtifactPathService Paths { get; } = new();
    public HybridQuant Quant { get; } = HybridQuant.CreatePureBaseline(BaselineQuants.Q4_K_M);
    public HybridQuant NativeQuant => HybridQuant.CreatePureBaseline(BaselineQuants.GetNativeQuant());
    public string NativePath => Paths.GetNativeBaseGgufPath();
    public string CandidatePath => Path.Combine(Root, "candidate.gguf");
    public string BinDir => Path.Combine(Root, "bin");
    public string PplExecutable => Path.Combine(BinDir, "llama-perplexity" + (OperatingSystem.IsWindows() ? ".exe" : ""));
    public string CandidateDir => Paths.GetBenchmarkDir(QuantizationService.GetHybridName(Quant));
    public string NativeDir => Path.Combine(Paths.BenchDir, "BF16");
    public string CorpusPath => Path.Combine(Paths.BenchDir, "_ppl_corpora", "ppl_corpus_general.txt");
    public string LogitsDir => Paths.GetBaseLogitsDirectory();
    public string ReferencePath => Path.Combine(LogitsDir, "kld_logits_general.bin");
    public string MetricsPath => Path.Combine(CandidateDir, "bench_metrics.json");

    private EvidenceFixture()
    {
        Cache.MagicQuantDirectory = Root;
        Cache.ModelDirectory = Path.Combine(Root, "fixture-model");
        Cache.ModelMagicQuantDirectory = Path.Combine(Root, "model-work");
        Cache.CurrentModelId = "fixture-" + Guid.NewGuid().ToString("N");
        Cache.CurrentArchitectureFamilyId = null;
        Cache.CurrentTensorGroupProfileId = null;
        Cache.TorchType = Cache.MainTorchType.BF16;
        Cache.LlamaBin = BinDir;
        DisableImatrix();
        foreach (string dir in new[] { Paths.GgufDir, BinDir, CandidateDir, Path.GetDirectoryName(CorpusPath)!, LogitsDir })
            Directory.CreateDirectory(dir);
        File.WriteAllText(NativePath, "native GGUF fixture bytes");
        File.WriteAllText(CandidatePath, "quantized GGUF fixture bytes");
        File.WriteAllText(CorpusPath, new string('a', 131072));
        foreach (string name in new[] { "llama-perplexity", "llama-quantize", "llama-bench", "llama-cli" })
            File.WriteAllText(Path.Combine(BinDir, name + (OperatingSystem.IsWindows() ? ".exe" : "")), "binary fixture " + name);
        File.WriteAllText(ReferencePath, "native serialized logits fixture");
    }

    public static async Task<EvidenceFixture> CreateAsync()
    {
        var f = new EvidenceFixture();
        try
        {
            var reference = await BenchmarkEvidenceService.CreateAsync(f.NativeQuant, f.NativePath,
                f.NativeDir, f.LogitsDir, ["general"], saveLogits: true);
            await BenchmarkEvidenceService.WriteReferenceEvidenceAsync(reference, f.LogitsDir, "general");
            return f;
        }
        catch { f.Dispose(); throw; }
    }

    public async Task<BenchmarkResult> WriteMeasurementAsync(double kld = 0.02)
    {
        var result = new BenchmarkResult
        {
            Evidence = await BenchmarkEvidenceService.CreateAsync(Quant, CandidatePath, CandidateDir, LogitsDir, ["general"]),
            ModelSizeBytes = (ulong)new FileInfo(CandidatePath).Length,
            Perplexity = new() { ["general"] = new PplMetrics { Ppl = 5, PplError = 0.1, Kld = kld } }
        };
        await BenchmarkEvidenceService.AtomicWriteAsync(MetricsPath, result);
        return result;
    }

    public Task<BenchmarkResult?> ReadAsync(string modelPath = "")
        => BenchmarkEvidenceService.TryReadCompatibleResultAsync(Quant, modelPath, CandidateDir, LogitsDir, ["general"]);

    public async Task ActivateImatrixAsync(string content)
    {
        Cache.IsImatrixAvailable = Cache.UseImatrix = true;
        Cache.ActiveImatrixPath = Path.Combine(Root, "active-imatrix.dat");
        await ReplaceAsync(Cache.ActiveImatrixPath, content);
        Cache.ActiveImatrixIdentityHash = await BenchmarkEvidenceService.HashFileAsync(Cache.ActiveImatrixPath);
    }

    public void DisableImatrix()
    {
        Cache.IsImatrixAvailable = Cache.UseImatrix = false;
        Cache.ActiveImatrixPath = Cache.ActiveImatrixIdentityHash = null;
    }

    public static async Task ReplaceAsync(string path, string contents)
    {
        DateTime stamp = File.Exists(path) ? File.GetLastWriteTimeUtc(path).AddSeconds(1) : DateTime.UtcNow;
        await File.WriteAllTextAsync(path, contents);
        File.SetLastWriteTimeUtc(path, stamp);
    }

    public void Dispose()
    {
        Cache.MagicQuantDirectory = _oldDirectory; Cache.ModelDirectory = _oldModelDirectory;
        Cache.ModelMagicQuantDirectory = _oldModelWork; Cache.CurrentModelId = _oldModelId;
        Cache.LlamaBin = _oldLlamaBin; Cache.TorchType = _oldTorchType;
        Cache.CurrentArchitectureFamilyId = _oldFamily; Cache.CurrentTensorGroupProfileId = _oldProfile;
        Cache.IsImatrixAvailable = _oldAvailable; Cache.UseImatrix = _oldUse;
        Cache.ActiveImatrixPath = _oldImatrixPath; Cache.ActiveImatrixIdentityHash = _oldImatrixHash;
        Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
        if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
    }
}
