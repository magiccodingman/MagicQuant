using System.Text.Json;
using System.Text.Json.Nodes;
using MagicQuant.Services;
using MagicQuant.Models;
using MagicQuant.Configuration;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ComponentQualificationManifestTests
{
    private static readonly string NativeHash = new('a', 64);

    [Fact]
    public async Task Scratch_growth_stops_writer_before_cleanup_and_checks_fast_completion()
    {
        string directory = Directory.CreateTempSubdirectory().FullName;
        string staged = Path.Combine(directory, "candidate.gguf");
        try
        {
            bool writerExited = false;
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
            await Assert.ThrowsAsync<IOException>(() => QuantizationService.MonitorQualifiedOutputAsync(
                staged, 16, async ct =>
                {
                    await File.WriteAllBytesAsync(staged, new byte[32], ct);
                    try { await Task.Delay(Timeout.InfiniteTimeSpan, ct); }
                    finally { writerExited = true; }
                    return 0;
                }, deadline.Token));
            Assert.True(writerExited);

            await Assert.ThrowsAsync<IOException>(() => QuantizationService.MonitorQualifiedOutputAsync(
                staged, 16, async ct =>
                {
                    await File.WriteAllBytesAsync(staged, new byte[32], ct);
                    return 0;
                }, CancellationToken.None));

            Assert.Equal(7, await QuantizationService.MonitorQualifiedOutputAsync(
                staged, 16, async ct =>
                {
                    await File.WriteAllBytesAsync(staged, new byte[16], ct);
                    return 7;
                }, CancellationToken.None));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void Qualified_manifest_round_trips_with_exact_payload_identity()
    {
        var manifest = Create();
        var parsed = ComponentQualificationManifest.Read(manifest.Write());

        Assert.Equal(manifest.SelectedPayload!.Tensors["table"], parsed.SelectedPayload!.Tensors["table"]);
        Assert.Equal(manifest.SelectedConstructionIdentity, parsed.SelectedConstructionIdentity);
    }

    [Fact]
    public void Inconclusive_alternative_cannot_be_declared_the_winner()
    {
        var manifest = Create() with { Alternatives = [new("construction", 34, [])] };
        Assert.Throws<InvalidDataException>(() => manifest.Write());
    }

    [Fact]
    public void Same_layout_and_size_cannot_use_a_foreign_checkpoint_payload()
    {
        var valid = Create();
        var invalid = valid with { SelectedPayload = valid.SelectedPayload! with { AuthoritativeSourceSha256 = new string('b', 64) } };
        Assert.Throws<InvalidDataException>(() => invalid.Write());
    }

    [Fact]
    public void Confirmed_objective_projects_normalized_estimates_and_reconciles_measured_bytes()
    {
        var manifest = Create();
        var fixedComponent = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, manifest);
        var conventional = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytes);
        var metadata = new GgufTensorReadResult
        {
            ProtectedTensors = new(manifest.SelectedPayload!.Tensors),
            ProtectedOptions = manifest.SelectedPayload.TensorOptions,
            TensorPayloadBytes = new() { ["table"] = 34 }
        };

        Assert.NotEqual(conventional.Identity, fixedComponent.Identity);
        Assert.Equal(66, fixedComponent.ProjectNormalizedEstimate(100));
        Assert.Equal(66, fixedComponent.Measure(100, metadata).OptimizationBytes);
        Assert.Equal(100, conventional.Measure(100, new()).OptimizationBytes);
        Assert.Throws<ArgumentOutOfRangeException>(() => fixedComponent.ProjectNormalizedEstimate(34));
    }

    [Fact]
    public void Source_preservation_manifest_requires_the_checkpoint_and_exact_policy()
    {
        var artifact = new MagicQuantCloneArtifact
        {
            SourcePreservation = new(NativeHash, ["per_layer_token_embd.weight", "Other.weight"], ["per_layer_token_embd.weight"])
        };
        var restored = JsonSerializer.Deserialize<MagicQuantCloneArtifact>(JsonSerializer.Serialize(artifact))!;
        var policy = Assert.IsType<SourceTensorPreservation>(restored.SourcePreservation);
        RepositoryCloneManifestService.VerifySourcePreservation(policy, NativeHash,
            ["Other.weight", "per_layer_token_embd.weight"]);
        Assert.Equal(["per_layer_token_embd.weight"], policy.ExactComponentNames);
        Assert.Throws<InvalidDataException>(() => RepositoryCloneManifestService.VerifySourcePreservation(
            policy with { ExactComponentNames = ["unprotected.weight"] }, NativeHash, policy.ExactNames));
        Assert.Throws<InvalidDataException>(() => RepositoryCloneManifestService.VerifySourcePreservation(
            policy, new string('b', 64), policy.ExactNames));
        Assert.Throws<InvalidDataException>(() => RepositoryCloneManifestService.VerifySourcePreservation(
            policy, NativeHash, ["per_layer_token_embd.weight", "other.weight"]));
    }

    [Fact]
    public void Resolved_clone_footprint_describes_the_current_measured_artifact()
    {
        var qualification = Create();
        var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
        var footprint = objective.Measure(100, new GgufTensorReadResult
        {
            TensorNames = ["table", "trunk"],
            ProtectedTensors = new(qualification.SelectedPayload!.Tensors),
            ProtectedOptions = qualification.SelectedPayload.TensorOptions,
            TensorPayloadBytes = new() { ["table"] = 34, ["trunk"] = 50 }
        });
        var artifact = new JsonObject { ["ResourceFootprint"] = new JsonObject { ["SerializedBytes"] = 200 } };

        RepositoryCloneManifestService.WriteMeasuredResourceFootprint(artifact, new CloneArtifactBuildRecord
        {
            ResourceFootprint = footprint,
            ResourceObjectiveIdentity = objective.Identity,
            ArtifactSha256 = NativeHash,
            EvidenceIdentityHash = new string('c', 64)
        });

        Assert.Single(artifact);
        var measured = artifact["resourceFootprint"]!.AsObject();
        Assert.Equal(100L, measured["SerializedBytes"]!.GetValue<long>());
        Assert.Equal(34L, measured["ExcludedComponentBytes"]!.GetValue<long>());
        Assert.Equal(66L, measured["OptimizationBytes"]!.GetValue<long>());
        Assert.Equal(50L, measured["NonComponentTensorPayloadBytes"]!.GetValue<long>());
        Assert.Equal(16L, measured["SerializedOverheadBytes"]!.GetValue<long>());
        Assert.Equal(NativeHash, measured["ArtifactSha256"]!.GetValue<string>());
        Assert.Equal(objective.Identity, measured["ResourceObjectiveIdentity"]!.GetValue<string>());

        RepositoryCloneManifestService.WriteMeasuredResourceFootprint(artifact, null);
        Assert.Empty(artifact);
    }

    [Fact]
    public async Task Clone_binds_component_identity_and_reports_excluded_bytes()
    {
        var manifest = Create();
        var artifact = new MagicQuantCloneArtifact
        {
            FileName = "qualified.gguf",
            TensorTypes = new() { ["table"] = "Q8_0" },
            ComponentQualification = JsonSerializer.Deserialize<JsonElement>(manifest.Write())
        };
        var parsed = QualifiedCloneRequest.Read(artifact);
        Assert.Equal("legacy", QualifiedCloneRequest.Bind("legacy", null));
        Assert.NotEqual("legacy", QualifiedCloneRequest.Bind("legacy", parsed));
        string directory = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, manifest);
            var footprint = objective.Measure(100, new GgufTensorReadResult
            {
                TensorNames = ["table", "trunk"],
                ProtectedTensors = new(manifest.SelectedPayload!.Tensors),
                ProtectedOptions = manifest.SelectedPayload.TensorOptions,
                TensorPayloadBytes = new() { ["table"] = 34, ["trunk"] = 50 }
            });
            string card = await new ReadmeGenerationService().GenerateCloneAsync(directory,
                "sample", "local map", false, [new()
                {
                    ManifestArtifact = artifact, ActualSizeBytes = 100, MeasuredComponentBytes = 34,
                    ResourceFootprint = footprint
                }]);
            Assert.Contains("| 34 | 50 | 16 | 66 | 100 |", await File.ReadAllTextAsync(card));
        }
        finally
        {
            Directory.Delete(directory, true);
        }

        artifact.TensorTypes["table"] = "BF16";
        Assert.Throws<InvalidDataException>(() => QualifiedCloneRequest.Read(artifact));
    }

    [Fact]
    public void Reconciled_frontier_rejects_wrong_artifact_and_preserves_physical_bytes()
    {
        var manifest = Create();
        var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, manifest);
        var measurement = new MeasuredDiscoveryFootprints(objective);
        var evidence = new BenchmarkEvidenceManifest
        {
            ModelSha256 = new string('f', 64),
            NativeSourceSha256 = NativeHash
        };
        evidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(evidence);
        var metadata = new GgufTensorReadResult
        {
            ProtectedTensors = new(manifest.SelectedPayload!.Tensors),
            ProtectedOptions = manifest.SelectedPayload.TensorOptions,
            TensorPayloadBytes = new() { ["table"] = 34 }
        };
        var quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0);
        var snapshot = new BenchmarkSnapshotRecord
        {
            Config = (TensorConfig)quant, Quant = quant, SizeBytes = 100, Kld = 0.005, Ppl = 2,
            EvidenceIdentityHash = evidence.IdentityHash
        };

        Assert.Throws<InvalidDataException>(() => MeasuredFrontierArchive.Frontier([snapshot], measurement));
        Assert.Throws<InvalidDataException>(() => measurement.Add(evidence, NativeHash, 100, metadata));
        measurement.Add(evidence, evidence.ModelSha256, 100, metadata);
        Assert.Equal(66UL, measurement.GetOptimizationBytes(snapshot));
        Assert.Equal(100UL, Assert.Single(MeasuredFrontierArchive.Frontier([snapshot], measurement)).SizeBytes);
    }

    [Fact]
    public void Fixed_payload_does_not_inflate_percent_growth_allowance()
    {
        var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, Create());

        Assert.Equal(103UL, objective.ApplyNormalizedGrowthLimit(100, 5));
        Assert.Equal(104UL, DiscoveryResourceObjective.ResolveNearBaselineUpperBound(100, 104, 5));
        Assert.Equal(104UL, DiscoveryResourceObjective.ResolveSourcePreservedNearBaselineUpperBound(100, 104, 5, 0));
        Assert.Equal(103UL, DiscoveryResourceObjective.ResolveSourcePreservedNearBaselineUpperBound(100, 104, 5, 34));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DiscoveryResourceObjective.ResolveSourcePreservedNearBaselineUpperBound(34, 104, 5, 34));
        Assert.Equal(103UL, DiscoveryResourceObjective.ResolveNearBaselineUpperBound(100, 104, 5, objective));
        Assert.Equal(102UL, DiscoveryResourceObjective.ResolveNearBaselineUpperBound(100, 102, 5, objective));
        Assert.Equal(94, objective.ResolveSerializedCeiling(100, 60));
        Assert.Equal(100, objective.ResolveSerializedCeiling(100, 200));
        Assert.Equal(100, objective.ResolveSerializedCeiling(100, null));
        Assert.Equal(long.MaxValue, objective.ResolveSerializedCeiling(long.MaxValue, long.MaxValue));
        Assert.Throws<InvalidDataException>(() => objective.ResolveSerializedCeiling(34, 60));
        Assert.Throws<ArgumentOutOfRangeException>(() => objective.ResolveSerializedCeiling(100, 0));
        Assert.Equal(105UL, DiscoveryResourceObjective.ApplySerializedGrowthLimit(100, 5));
        Assert.Equal(100UL, objective.ApplyNormalizedGrowthLimit(100, 0));
        Assert.Equal(ulong.MaxValue, objective.ApplyNormalizedGrowthLimit(ulong.MaxValue - 1, 5));
    }

    [Fact]
    public void Pinned_rehearsal_calibration_requires_the_expected_applied_matrix()
    {
        string expected = new('a', 64);
        QualifiedCandidateSampleService.VerifyExpectedImatrix(null, null);
        QualifiedCandidateSampleService.VerifyExpectedImatrix(expected.ToUpperInvariant(), expected);
        Assert.Throws<InvalidDataException>(() => QualifiedCandidateSampleService.VerifyExpectedImatrix(expected, null));
        Assert.Throws<InvalidDataException>(() => QualifiedCandidateSampleService.VerifyExpectedImatrix(expected, new string('b', 64)));
    }

    [Theory]
    [InlineData(2936, 512, true)]
    [InlineData(898, 512, false)]
    [InlineData(2936, 256, false)]
    [InlineData(null, null, false)]
    public void Pinned_production_calibration_rejects_partial_or_incompatible_coverage(
        int? actualCount, int? actualSize, bool compatible)
    {
        var metadata = new GgufTensorReadResult { ImatrixChunkCount = actualCount, ImatrixChunkSize = actualSize };
        if (compatible)
            ImatrixService.ValidateRequiredCoverage(metadata, 2936, 512);
        else
            Assert.Throws<InvalidDataException>(() => ImatrixService.ValidateRequiredCoverage(metadata, 2936, 512));
    }

    [Fact]
    public void Qualified_rehearsal_preflight_requires_a_bounded_explicit_request()
    {
        string directory = Directory.CreateTempSubdirectory().FullName;
        try
        {
            string model = Directory.CreateDirectory(Path.Combine(directory, "model")).FullName;
            string artifact = Path.Combine(directory, "prepared.gguf");
            string corpus = Path.Combine(directory, "corpus.txt");
            string qualification = Path.Combine(directory, "qualification.json");
            string logits = Directory.CreateDirectory(Path.Combine(directory, "reference")).FullName;
            File.WriteAllText(Path.Combine(logits, "kld_logits_general.bin"), "fixture logits");
            File.WriteAllText(Path.Combine(logits, "kld_logits_general.evidence.json"), "{}");
            File.WriteAllText(artifact, "fixture");
            File.WriteAllText(corpus, "fixture corpus");
            File.WriteAllText(qualification, Create().Write());
            File.WriteAllText(Path.Combine(model, "weights.safetensors"), "fixture");
            File.WriteAllText(Path.Combine(model, "config.json"), "{}");

            var config = MagicQuantYamlConfig.CreateDefault();
            config.Paths.ModelDir = model;
            config.Identity.ArchitectureFamilyName = "fixture";
            config.Source.GgufPath = artifact;
            config.Output.OutputDir = Path.Combine(directory, "output");
            config.Hardware.BenchmarkGpuIndex = 0;
            config.QualifiedRehearsal = new()
            {
                QualificationPath = qualification, ComponentGgufPath = artifact, CorpusPath = corpus,
                ReferenceLogitsDirectory = logits, MaximumArtifactBytes = 1024, TokenTarget = 256
            };

            CommandPreflight.Validate("pipeline", config, []);
            Assert.False(Directory.Exists(config.Output.OutputDir));

            config.Flags.UseImatrix = true;
            config.QualifiedRehearsal.ExpectedAppliedImatrixSha256 = "invalid";
            Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", config, []));
            config.QualifiedRehearsal.ExpectedAppliedImatrixSha256 = new string('a', 64);
            CommandPreflight.Validate("pipeline", config, []);
            config.Flags.UseImatrix = false;
            Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", config, []));
            config.QualifiedRehearsal.ExpectedAppliedImatrixSha256 = null;

            string donorPath = Path.Combine(directory, "donor.json");
            const string donorJson = """
                {"originalArtifactIdentity":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                 "originalTensorAssignments":{"table":"Q8_0"},"eligibility":"ComponentAndDiscovery"}
                """;
            File.WriteAllText(donorPath, donorJson);
            config.QualifiedRehearsal.ExternalRecipePath = donorPath;
            Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", config, []));
            config.QualifiedRehearsal.ExternalRecipeCarrier = "Q4_0";
            CommandPreflight.Validate("pipeline", config, []);
            File.WriteAllText(donorPath, donorJson.Replace("ComponentAndDiscovery", "ComponentOnly", StringComparison.Ordinal));
            Assert.Throws<InvalidDataException>(() => CommandPreflight.Validate("pipeline", config, []));
            File.WriteAllText(donorPath, donorJson);

            config.Flags.ForceRefreshHardwareProbe = true;
            Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", config, []));
            config.Flags.ForceRefreshHardwareProbe = false;
            config.QualifiedRehearsal.MaximumArtifactBytes = 0;
            Assert.Throws<InvalidOperationException>(() => CommandPreflight.Validate("pipeline", config, []));
        }
        finally
        {
            Directory.Delete(directory, true);
        }
    }

    [Fact]
    public void Isolation_requires_consistent_source_preservation_coordinates()
    {
        var footprint = new SourcePreservationResourceReceipt(1, "unused", "unused", 120, 34, 82, 4);
        Assert.Equal(86UL, IsolationOptimizationService.ResolveVerifiedDecisionBytes(120, 34, footprint));
        Assert.Throws<InvalidDataException>(() => IsolationOptimizationService.ResolveVerifiedDecisionBytes(120, 34, null));
        Assert.Throws<InvalidDataException>(() => IsolationOptimizationService.ResolveVerifiedDecisionBytes(121, 34, footprint));
        Assert.Throws<InvalidDataException>(() => IsolationOptimizationService.ResolveVerifiedDecisionBytes(120, 33, footprint));
    }

    [Fact]
    public void Isolation_bad_trade_uses_resource_denominator_and_preserves_mixed_tradeoffs()
    {
        Assert.True(IsolationOptimizationService.ShouldEliminateAsBadTrade(
            120, 116, 0.1, 0.3, 1, 1, 4, out _));
        Assert.False(IsolationOptimizationService.ShouldEliminateAsBadTrade(
            86, 82, 0.1, 0.3, 1, 1, 4, out _));
        Assert.False(IsolationOptimizationService.ShouldEliminateAsBadTrade(
            120, 116, 0.1, 0.3, 1, 0.5, 4, out _));
    }

    [Fact]
    public async Task Rehearsal_replays_resource_frontier_from_retained_evidence_without_ggufs()
    {
        string root = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var qualification = Create();
            var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
            async Task<string> Record(string name, BaselineQuants carrier, ulong bytes, double kld, int ngl,
                bool external = false, string? restoreGroup = null, string? payload = null, double? referencePpl = null, string[]? restoreGroups = null)
            {
                string directory = Directory.CreateDirectory(Path.Combine(root, name)).FullName;
                var evidence = new BenchmarkEvidenceManifest
                {
                    ModelSha256 = new(name[0], 64), RecipeHash = new('a', 64),
                    NativeSourceSha256 = NativeHash, EvaluatorHash = "evaluator", ExecutionPolicyHash = "route",
                    QualifiedPayloadIdentity = payload ?? QualifiedCloneRequest.Identity(qualification),
                    TokenTarget = 256, CompareLogits = true,
                    Domains = new()
                    {
                        ["general"] = new() { CorpusSha256 = "corpus", ReferenceDefinitionHash = "definition", ReferenceLogitsSha256 = "logits" }
                    }
                };
                string? normalizedIdentity = null;
                string? originalRecipeHash = null;
                if (external)
                {
                    var donor = ComponentRecipeNormalization.ReadDiscoveryDonor("""
                        {"originalArtifactIdentity":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                         "originalTensorAssignments":{"table":"Q8_0"},"eligibility":"ComponentAndDiscovery"}
                        """);
                    originalRecipeHash = BenchmarkEvidenceService.HashJson(donor);
                    var effective = new Dictionary<string, string> { ["table"] = "BF16" };
                    normalizedIdentity = ComponentRecipeNormalization.ComputeIdentity(
                        donor.OriginalArtifactIdentity, evidence.QualifiedPayloadIdentity!, effective);
                    var normalized = new NormalizedComponentRecipe(donor.OriginalArtifactIdentity, normalizedIdentity, effective);
                    evidence.NormalizedConstructionPolicyHash = new string('1', 64);
                    evidence.RecipeHash = BenchmarkEvidenceService.BindNormalizedRecipe(normalizedIdentity, carrier.CanonicalKey,
                        evidence.QualifiedPayloadIdentity, evidence.NormalizedConstructionPolicyHash);
                    Assert.NotEqual(evidence.RecipeHash, BenchmarkEvidenceService.BindNormalizedRecipe(
                        normalizedIdentity, carrier.CanonicalKey, evidence.QualifiedPayloadIdentity, new string('2', 64)));
                    Assert.NotEqual(evidence.RecipeHash, BenchmarkEvidenceService.BindNormalizedRecipe(
                        normalizedIdentity, carrier.CanonicalKey, evidence.QualifiedPayloadIdentity));
                    await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.OriginalRecipeFile), donor);
                    await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.NormalizedRecipeFile), normalized);
                }
                var candidate = QualifiedCandidateSampleService.CreateCandidateWithRestorations(
                    carrier, restoreGroups ?? (restoreGroup == null ? [] : [restoreGroup]), "BF16");
                evidence.QualifiedRestorationIdentity = BenchmarkEvidenceService.GetQualifiedRestorationIdentity(candidate);
                evidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(evidence);
                string metrics = Path.Combine(directory, QualifiedRehearsalArchive.MetricsFile);
                await BenchmarkEvidenceService.AtomicWriteAsync(metrics, new BenchmarkResult
                {
                    Evidence = evidence, ModelSizeBytes = bytes, LlamaBench = new() { Ngl = ngl },
                    Perplexity = new() { ["general"] = new() { Ppl = 2, Kld = kld, ReferencePpl = referencePpl } }
                });
                string? placementHash = null;
                if (external)
                {
                    string log = Path.Combine(directory, QualifiedRehearsalArchive.GeneralLogFile);
                    string[] lines =
                    [
                        "I add: tensor table (size = 0 MiB) lazy read enabled",
                        "I add: tensor other (size = 0 MiB) lazy read enabled",
                        "I load_tensors: ROCm0 model buffer size = 2.50 MiB",
                        $"I load_tensors: offloaded {ngl}/42 layers to GPU",
                        "Mean PPL(base) : 2.0 ± 0.1"
                    ];
                    await File.WriteAllLinesAsync(log, lines);
                    var observations = BenchmarkLogParser.ParseLoaderPlacement(lines, ["table", "unknown"]);
                    Assert.Equal("lazy-read-reported", observations.Components["table"]);
                    Assert.Equal("unobserved", observations.Components["unknown"]);
                    Assert.False(observations.Components.ContainsKey("other"));
                    Assert.Equal(new LoaderModelBuffer("ROCm0", 2.5), Assert.Single(observations.ModelBuffers));
                    var placement = new QualifiedLoaderPlacementReceipt(evidence.IdentityHash, evidence.ModelSha256,
                        await BenchmarkEvidenceService.HashFileAsync(log), ngl, observations);
                    string path = Path.Combine(directory, QualifiedRehearsalArchive.PlacementFile);
                    await BenchmarkEvidenceService.AtomicWriteAsync(path, placement);
                    placementHash = await BenchmarkEvidenceService.HashFileAsync(path);
                }
                var receipt = new QualifiedSampleReceipt(1, Guid.NewGuid(), objective.Identity,
                    evidence.QualifiedPayloadIdentity!, evidence.IdentityHash, evidence.ModelSha256,
                    await BenchmarkEvidenceService.HashFileAsync(metrics), carrier.Names[0],
                    TensorConfigIdentity.ToKey((TensorConfig)candidate), null,
                    (long)bytes, 34, (long)bytes - 34, (long)bytes - 38, 4, normalizedIdentity, originalRecipeHash, restoreGroup,
                    restoreGroup == null && restoreGroups == null ? null : "BF16", placementHash, RestoredGroups: restoreGroups);
                await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.ReceiptFile), receipt);
                return directory;
            }

            string original = await Record("a-original", BaselineQuants.Q4_0, 100, 0.2, 12);
            _ = await Record("b-different-route", BaselineQuants.Q8_0, 90, 0.0001, 11);
            string current = await Record("c-current", BaselineQuants.Q8_0, 120, 0.1, 12, referencePpl: 2);
            string external = await Record("d-external", BaselineQuants.Q8_0, 116, 0.15, 12, external: true);
            _ = await Record("e-different-component", BaselineQuants.Q4_0, 90, 0.0001, 12, payload: new('f', 64));
            var (externalReceipt, externalMetrics, _) = await QualifiedRehearsalArchive.ReadAsync(external, CancellationToken.None);
            Assert.Throws<InvalidDataException>(() => new MeasuredDiscoveryFootprints(objective).AddRetained(
                externalMetrics.Evidence!, externalReceipt with { SerializedOverheadBytes = 5 }, externalReceipt.PayloadIdentity));
            Task<(string Directory, BenchmarkResult Result)?> Reuse(int layers, long ceiling, string? imatrix)
                => QualifiedRehearsalArchive.FindReusableAsync(root, objective, externalReceipt.PayloadIdentity,
                    externalReceipt.ConfigKey, externalReceipt.OriginalRecipeHash, imatrix, layers, ceiling,
                    identity =>
                    {
                        Assert.Equal(externalReceipt.NormalizedRecipeIdentity, identity);
                        return Task.FromResult(externalMetrics.Evidence!);
                    }, CancellationToken.None);
            Assert.Equal(external, (await Reuse(12, 116, null))?.Directory);
            Assert.Null(await Reuse(11, 116, null));
            Assert.Null(await Reuse(12, 115, null));
            Assert.Null(await Reuse(12, 116, new string('f', 64)));

            await QualifiedRehearsalArchive.WriteFrontierAsync(current, qualification, objective, CancellationToken.None);
            using var json = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(current, "qualified-frontier.json")));
            Assert.Equal(3, json.RootElement.GetProperty("ComparableMeasurements").GetInt32());
            Assert.Equal(7, json.RootElement.GetProperty("SchemaVersion").GetInt32());
            Assert.Equal(12, json.RootElement.GetProperty("ReferenceOffloadLayers").GetInt32());
            Assert.Equal(34, Assert.Single(json.RootElement.GetProperty("FixedComponentTensors").EnumerateArray())
                .GetProperty("ByteCount").GetInt64());
            var firstRow = json.RootElement.GetProperty("Frontier")[0];
            Assert.Equal(34, firstRow.GetProperty("FixedComponentBytes").GetInt64());
            Assert.Equal(82, firstRow.GetProperty("OtherTensorPayloadBytes").GetInt64());
            Assert.Equal(4, firstRow.GetProperty("GgufOverheadBytes").GetInt64());
            Assert.Equal(JsonValueKind.Null, json.RootElement.GetProperty("AppliedImatrixSha256").ValueKind);
            Assert.Equal(new long[] { 86, 82, 66 }, json.RootElement.GetProperty("Frontier").EnumerateArray()
                .Select(row => row.GetProperty("OptimizationBytes").GetInt64()));

            Assert.Equal(json.RootElement.GetProperty("Frontier").GetRawText(),
                json.RootElement.GetProperty("TotalSerializedFrontier").GetRawText());

            var loaderRow = Assert.Single(json.RootElement.GetProperty("Frontier").EnumerateArray(),
                row => row.GetProperty("EvidenceIdentityHash").GetString() == externalReceipt.EvidenceIdentityHash);
            var modelBuffer = Assert.Single(loaderRow.GetProperty("ObservedLoaderModelBuffersMiB").EnumerateArray());
            Assert.Equal("ROCm0", modelBuffer.GetProperty("Name").GetString());
            Assert.Equal(2.5, modelBuffer.GetProperty("MiB").GetDouble());
            Assert.Equal("lazy-read-reported", loaderRow.GetProperty("ReportedComponentPlacement").GetProperty("table").GetString());

            var changedGate = Assert.Single(json.RootElement.GetProperty("SizeGatesAgainstCurrent").EnumerateArray(),
                pair => pair.GetProperty("TotalSmallGain").GetBoolean() != pair.GetProperty("ObjectiveSmallGain").GetBoolean());
            Assert.Equal(2, changedGate.GetProperty("MatchedReferencePpl").GetDouble());
            Assert.False(changedGate.GetProperty("TotalCombinedBadTrade").GetBoolean());
            Assert.False(changedGate.GetProperty("ObjectiveCombinedBadTrade").GetBoolean());
            Assert.Contains(json.RootElement.GetProperty("SizeGatesAgainstCurrent").EnumerateArray(),
                pair => pair.GetProperty("TotalCombinedBadTrade").ValueKind == JsonValueKind.Null);
            Assert.True(changedGate.GetProperty("TotalSmallGain").GetBoolean());
            Assert.False(changedGate.GetProperty("TotalKldOnlyBadTrade").GetBoolean());
            Assert.False(changedGate.GetProperty("ObjectiveKldOnlyBadTrade").GetBoolean());
            Assert.True(IsolationOptimizationService.IsKldOnlyBadTrade(120, 116, 0.1, 0.3, 4, 2.5, out _));
            Assert.False(IsolationOptimizationService.IsKldOnlyBadTrade(86, 82, 0.1, 0.3, 4, 2.5, out _));
            Assert.Equal(100d * 4 / 120, changedGate.GetProperty("TotalGainPercent").GetDouble(), 10);
            Assert.Equal(100d * 4 / 86, changedGate.GetProperty("ObjectiveGainPercent").GetDouble(), 10);
            Assert.Equal(Config.SelectionNearBaselineMaxSizeGrowthPercent,
                json.RootElement.GetProperty("NearAnchorMaxGrowthPercent").GetDouble());
            Assert.Equal(DiscoveryResourceObjective.ResolveNearBaselineUpperBound(116, 120, Config.SelectionNearBaselineMaxSizeGrowthPercent),
                changedGate.GetProperty("NearTotalSerializedCeiling").GetUInt64());
            Assert.Equal(DiscoveryResourceObjective.ResolveNearBaselineUpperBound(116, 120, Config.SelectionNearBaselineMaxSizeGrowthPercent, objective),
                changedGate.GetProperty("NearObjectiveSerializedCeiling").GetUInt64());

            string qualificationPath = Path.Combine(root, "qualification.json");
            await File.WriteAllTextAsync(qualificationPath, qualification.Write());
            var replay = new MagicQuant.Commands.ReplayQualifiedRehearsal();
            await replay.Run([
                new() { Name = "measurement-dir", Value = current + Path.DirectorySeparatorChar },
                new() { Name = "qualification", Value = qualificationPath }
            ]);
            string frontierPath = Path.Combine(current, "qualified-frontier.json");
            using var unchanged = JsonDocument.Parse(await File.ReadAllTextAsync(frontierPath));
            string? contextIdentity = json.RootElement.GetProperty("DiscoveryContextIdentity").GetString();
            Assert.Equal(contextIdentity, unchanged.RootElement.GetProperty("DiscoveryContextIdentity").GetString());

            await replay.Run([
                new() { Name = "measurement-dir", Value = current },
                new() { Name = "qualification", Value = qualificationPath },
                new() { Name = "max-small-gain-percent", Value = "5" }
            ]);
            using var changed = JsonDocument.Parse(await File.ReadAllTextAsync(frontierPath));
            Assert.NotEqual(contextIdentity, changed.RootElement.GetProperty("DiscoveryContextIdentity").GetString());
            Assert.Equal(5, changed.RootElement.GetProperty("BadTradeSizeGateMaxPercent").GetDouble());
            Assert.Equal(json.RootElement.GetProperty("Frontier").GetRawText(), changed.RootElement.GetProperty("Frontier").GetRawText());

            var selection = Config.Current.CandidateSelection;
            double previousGap = selection.MinimumNeighborGapFractionOfGlobalSpan;
            try
            {
                selection.MinimumNeighborGapFractionOfGlobalSpan = 0.25;
                await QualifiedRehearsalArchive.WriteFrontierAsync(current, qualification, objective, CancellationToken.None);
                using var spaced = JsonDocument.Parse(await File.ReadAllTextAsync(frontierPath));
                var spacing = spaced.RootElement.GetProperty("Spacing");
                var totalSpaced = spacing.GetProperty("TotalSurvivorEvidenceIdentities");
                var objectiveSpaced = spacing.GetProperty("ObjectiveSurvivorEvidenceIdentities");
                Assert.Equal(2, totalSpaced.GetArrayLength());
                Assert.Equal(totalSpaced.GetRawText(), objectiveSpaced.GetRawText());
            }
            finally { selection.MinimumNeighborGapFractionOfGlobalSpan = previousGap; }

            string normalizedFile = Path.Combine(external, QualifiedRehearsalArchive.NormalizedRecipeFile);
            string savedRecipe = await File.ReadAllTextAsync(normalizedFile);
            await File.WriteAllTextAsync(normalizedFile, savedRecipe.Replace("BF16", "Q4_0", StringComparison.Ordinal));
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                QualifiedRehearsalArchive.WriteFrontierAsync(current, qualification, objective, CancellationToken.None));
            await File.WriteAllTextAsync(normalizedFile, savedRecipe);

            _ = await Record("f-source-restored", BaselineQuants.Q4_0, 104, 0.17, 12, restoreGroup: "attn_q");
            _ = await Record("a-wrong-context", BaselineQuants.Q4_0, 103, 0.01, 11, restoreGroup: "attn_q");
            string restored = await Record("e-restored", BaselineQuants.Q8_0, 123, 0.08, 12, restoreGroup: "attn_q");
            await QualifiedRehearsalArchive.WriteFrontierAsync(restored, qualification, objective, CancellationToken.None);
            using var restoredJson = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(restored, "qualified-frontier.json")));
            var comparison = restoredJson.RootElement.GetProperty("RestorationAgainstCarrier");
            Assert.Equal(86, comparison.GetProperty("CarrierOptimizationBytes").GetInt64());
            Assert.Equal(89, comparison.GetProperty("RestoredOptimizationBytes").GetInt64());
            Assert.Equal(-0.02, comparison.GetProperty("DeltaOfReferenceKld").GetDouble(), 10);
            var transfer = Assert.Single(restoredJson.RootElement.GetProperty("RestorationTransferChecks").EnumerateArray());
            Assert.Equal(90, transfer.GetProperty("PredictedOptimizationBytes").GetInt64());
            Assert.Equal(89, transfer.GetProperty("MeasuredOptimizationBytes").GetInt64());
            Assert.Equal(1, transfer.GetProperty("OptimizationBytesError").GetInt64());
            Assert.Equal(0.07, transfer.GetProperty("PredictedReferenceKld").GetDouble(), 10);
            Assert.Equal(-0.01, transfer.GetProperty("ReferenceKldError").GetDouble(), 10);

            _ = await Record("a-pair-source", BaselineQuants.Q4_0, 108, 0.14, 12,
                restoreGroups: ["attn_q", "attn_kv"]);
            string paired = await Record("a-pair-target", BaselineQuants.Q8_0, 126, 0.06, 12,
                restoreGroups: ["attn_kv", "attn_q"]);
            await QualifiedRehearsalArchive.WriteFrontierAsync(paired, qualification, objective, CancellationToken.None);
            using var pairedJson = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(paired, "qualified-frontier.json")));
            var pairedTransfer = Assert.Single(pairedJson.RootElement.GetProperty("RestorationTransferChecks").EnumerateArray());
            Assert.Equal(94, pairedTransfer.GetProperty("PredictedOptimizationBytes").GetInt64());
            Assert.Equal(92, pairedTransfer.GetProperty("MeasuredOptimizationBytes").GetInt64());

            Assert.Equal(JsonValueKind.Null, pairedJson.RootElement.GetProperty("RestorationInteraction").ValueKind);
            _ = await Record("a-second-single-wrong-route", BaselineQuants.Q8_0, 121, 0.001, 11, restoreGroup: "attn_kv");
            _ = await Record("a-second-single", BaselineQuants.Q8_0, 125, 0.09, 12, restoreGroup: "attn_kv");
            await QualifiedRehearsalArchive.WriteFrontierAsync(paired, qualification, objective, CancellationToken.None);
            using var pairedComplete = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(paired, "qualified-frontier.json")));
            var interaction = pairedComplete.RootElement.GetProperty("RestorationInteraction");
            Assert.Equal(2, interaction.GetProperty("SingleRestorationEvidenceIdentities").GetArrayLength());
            Assert.Equal(94, interaction.GetProperty("AdditiveOptimizationBytes").GetInt64());
            Assert.Equal(-2, interaction.GetProperty("OptimizationBytesInteraction").GetInt64());
            Assert.Equal(0.07, interaction.GetProperty("AdditiveReferenceKld").GetDouble(), 10);
            Assert.Equal(-0.01, interaction.GetProperty("ReferenceKldInteraction").GetDouble(), 10);

            string placementLog = Path.Combine(external, QualifiedRehearsalArchive.GeneralLogFile);
            string originalPlacementLog = await File.ReadAllTextAsync(placementLog);
            await File.AppendAllTextAsync(placementLog, "\n");
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                QualifiedRehearsalArchive.WriteFrontierAsync(current, qualification, objective, CancellationToken.None));
            await File.WriteAllTextAsync(placementLog, originalPlacementLog);

            string placementPath = Path.Combine(external, QualifiedRehearsalArchive.PlacementFile);
            string savedPlacement = await File.ReadAllTextAsync(placementPath);
            var placementReceipt = JsonSerializer.Deserialize<QualifiedLoaderPlacementReceipt>(savedPlacement)!;
            await File.WriteAllTextAsync(placementLog, originalPlacementLog.Replace("offloaded 12/42", "offloaded 11/42"));
            await BenchmarkEvidenceService.AtomicWriteAsync(placementPath, placementReceipt with
            {
                LogSha256 = await BenchmarkEvidenceService.HashFileAsync(placementLog)
            });
            string receiptPath = Path.Combine(external, QualifiedRehearsalArchive.ReceiptFile);
            await BenchmarkEvidenceService.AtomicWriteAsync(receiptPath, externalReceipt with
            {
                PlacementReceiptSha256 = await BenchmarkEvidenceService.HashFileAsync(placementPath)
            });
            var wrongRoute = await Assert.ThrowsAsync<InvalidDataException>(() => Reuse(12, 116, null));
            Assert.Contains("recorded offload route", wrongRoute.Message);
            await File.WriteAllTextAsync(placementLog, originalPlacementLog);
            await File.WriteAllTextAsync(placementPath, savedPlacement);
            await BenchmarkEvidenceService.AtomicWriteAsync(receiptPath, externalReceipt);

            // A metrics edit cannot reuse the previous receipt.
            await File.AppendAllTextAsync(Path.Combine(original, QualifiedRehearsalArchive.MetricsFile), "\n");
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                QualifiedRehearsalArchive.WriteFrontierAsync(current, qualification, objective, CancellationToken.None));
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }

    [Fact]
    public void Normalized_recipe_scope_cannot_reuse_original_external_comparison()
    {
        string originalHash = new('a', 64);
        var original = new BenchmarkEvidenceManifest { RecipeHash = originalHash, ModelSha256 = new('b', 64) };
        original.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(original);
        string payload = QualifiedCloneRequest.Identity(Create());
        var normalized = new BenchmarkEvidenceManifest
        {
            RecipeHash = BenchmarkEvidenceService.BindQualifiedRecipe(originalHash, payload),
            QualifiedPayloadIdentity = payload
        };

        Assert.Equal(originalHash, BenchmarkEvidenceService.BindQualifiedRecipe(originalHash, null));
        Assert.False(BenchmarkEvidenceService.IsCompatible(original, normalized));
        Assert.NotEqual(normalized.RecipeHash, BenchmarkEvidenceService.BindQualifiedRecipe(originalHash, new string('c', 64)));
    }

    private static ComponentQualificationManifest Create()
    {
        var tensor = new ProtectedTensor("Q8_0", "32,1", 34, new string('d', 64));
        var selection = new QualifiedComponentPayload(NativeHash,
            new Dictionary<string, ProtectedTensor> { ["table"] = tensor }, JsonSerializer.SerializeToElement(new { }));
        return new(
            1, "table", NativeHash, new string('b', 64), new string('c', 64), new(0.01, 0.01, 0.01, 0.01),
            [new("balanced", "general")],
            [new("construction", 34, [new("balanced", "general", 0, 0, 0, 0, true, true, new string('e', 64))], ComponentQualificationManifest.PayloadIdentity(selection))],
            "construction", selection);
    }
}
