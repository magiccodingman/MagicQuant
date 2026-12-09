using System.Text.Json;
using MagicQuant.Models;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class QualifiedComponentFactAttribute : FactAttribute
{
    public QualifiedComponentFactAttribute()
    {
        foreach (string name in new[] { "MQ_SMOKE_RUNTIME_ROOT", "MQ_SMOKE_OUTPUT", "MQ_SMOKE_LLAMA_BIN",
                     "MQ_SMOKE_COMPONENT_SOURCE", "MQ_SMOKE_COMPONENT_DONOR" })
        {
            if (Environment.GetEnvironmentVariable(name) == null)
            {
                Skip = $"Set {name} for the exact-map component construction fixture.";
                break;
            }
        }
    }
}

public sealed class QualifiedComponentArtifactSmokeTests
{
    [QualifiedComponentFact]
    public async Task Exact_build_reconciles_component_and_total_bytes_on_existing_model()
    {
        string Required(string name) => Environment.GetEnvironmentVariable(name)!;
        var previous = Config.Current;
        var oldScratch = Cache.ScratchRoots;
        var oldPaths = (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin);
        string root = Path.Combine(Required("MQ_SMOKE_OUTPUT"), "component-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var config = MagicQuantYamlConfig.CreateDefault();
            config.Source.GgufPath = Required("MQ_SMOKE_COMPONENT_SOURCE");
            Config.Load(config);
            Cache.ModelDirectory = root;
            Cache.ModelMagicQuantDirectory = Path.Combine(root, "MagicQuant");
            Cache.MagicQuantDirectory = Required("MQ_SMOKE_RUNTIME_ROOT");
            Cache.LlamaBin = Required("MQ_SMOKE_LLAMA_BIN");
            Cache.ScratchRoots = [root];

            const string name = "token_embd.weight";
            var python = new PythonManager(Cache.MagicQuantDirectory);
            var reader = new GgufMetadataReader(python);
            var donorPath = Required("MQ_SMOKE_COMPONENT_DONOR");
            var donor = await reader.ReadAsync(donorPath, root, protectedNames: [name]);
            string sourceHash = await BenchmarkEvidenceService.HashFileAsync(config.Source.GgufPath);
            var payload = new QualifiedComponentPayload(sourceHash, donor.ProtectedTensors, donor.ProtectedOptions);
            var tensor = payload.Tensors[name];
            // Synthetic observations only. This fixture exercises construction and provenance, not fidelity.
            var qualification = new ComponentQualificationManifest(1, "embedding-fixture", sourceHash,
                new string('b', 64), new string('c', 64), new(0, 0, 0, 0), [new("fixture", "fixture")],
                [new("fixture", tensor.ByteCount, [new("fixture", "fixture", 0, 0, 0, 0, true, true, new string('e', 64))],
                    ComponentQualificationManifest.PayloadIdentity(payload))], "fixture", payload);
            var quantizer = new QuantizationService(new BenchmarkService(python));

            var original = donor.TensorTypes.ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
            original[name] = tensor.Scheme == "BF16" ? "Q8_0" : "BF16";
            string originalIdentity = BenchmarkEvidenceService.HashJson(original);
            var recipe = new ExternalComponentRecipe(originalIdentity, original, ComponentDonorEligibility.ComponentAndDiscovery);
            var (normalizedLease, footprint, normalized) = await quantizer.BuildQualifiedRehearsalLeaseAsync(
                HybridQuant.CreatePureBaseline(BaselineQuants.Q4_0), donorPath, qualification,
                2L * 1024 * 1024 * 1024, recipe, CancellationToken.None);
            await using var normalizedLifetime = normalizedLease;
            string output = normalizedLease.GgufPath;
            Assert.NotNull(normalized);
            Assert.Equal(originalIdentity, normalized.OriginalArtifactIdentity);
            Assert.NotEqual(tensor.Scheme, original[name]);
            Assert.Equal(tensor.Scheme, normalized.EffectiveTensorAssignments[name]);
            var observed = await reader.ReadAsync(output, root, protectedNames: [name]);
            var evidence = new MQ.DB.Models.BenchmarkEvidenceManifest
            {
                ModelSha256 = await BenchmarkEvidenceService.HashFileAsync(output),
                NativeSourceSha256 = sourceHash
            };
            evidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(evidence);
            var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
            var measured = await new MeasuredDiscoveryFootprints(objective).CaptureAsync(
                evidence, output, reader, root, CancellationToken.None);
            Assert.Equal(footprint, measured);

            Assert.Equal(tensor, observed.ProtectedTensors[name]);
            Assert.Equal(new FileInfo(output).Length, footprint.SerializedBytes);
            Assert.Equal(tensor.ByteCount, footprint.ExcludedComponentBytes);
            Assert.Equal(footprint.SerializedBytes - tensor.ByteCount, footprint.OptimizationBytes);
            Assert.Equal(footprint.OptimizationBytes, footprint.NonComponentTensorPayloadBytes + footprint.SerializedOverheadBytes);
            var emittedReceipt = ComponentQualificationManifest.Read(await File.ReadAllTextAsync(output + ".qualification.json"));
            Assert.Equal("fixture", emittedReceipt.SelectedConstructionIdentity);
            await normalizedLease.DisposeAsync();
            Assert.False(Directory.Exists(normalizedLease.LeaseDirectory));
            Assert.True(File.Exists(normalizedLease.PrimaryLogPath));

            var restored = QualifiedCandidateSampleService.CreateCandidate(BaselineQuants.Q8_0, "attn_q", "BF16");
            restored.SetExactOverride(TReg.AttnKV, TensorWeightScheme.BF16);
            var (lease, candidateFootprint, _) = await quantizer.BuildQualifiedRehearsalLeaseAsync(
                restored, donorPath, qualification, 2L * 1024 * 1024 * 1024, donor: null, CancellationToken.None);
            await using (lease)
            {
                var candidateMetadata = await reader.ReadAsync(lease.GgufPath, root, protectedNames: [name]);
                Assert.Equal(tensor, candidateMetadata.ProtectedTensors[name]);
                Assert.Contains(candidateMetadata.TensorTypes, pair => pair.Key != name && pair.Value == "Q8_0");
                var restoredTensors = candidateMetadata.TensorTypes
                    .Where(pair => pair.Key.EndsWith(".attn_q.weight", StringComparison.Ordinal)).ToArray();
                Assert.NotEmpty(restoredTensors);
                Assert.All(restoredTensors, pair => Assert.Equal("BF16", pair.Value));
                var restoredKv = candidateMetadata.TensorTypes.Where(pair =>
                    pair.Key.EndsWith(".attn_k.weight", StringComparison.Ordinal) ||
                    pair.Key.EndsWith(".attn_v.weight", StringComparison.Ordinal)).ToArray();
                Assert.Contains(restoredKv, pair => pair.Key.EndsWith(".attn_k.weight", StringComparison.Ordinal));
                Assert.Contains(restoredKv, pair => pair.Key.EndsWith(".attn_v.weight", StringComparison.Ordinal));
                Assert.All(restoredKv, pair => Assert.Equal("BF16", pair.Value));
                Assert.Equal(tensor.ByteCount, candidateFootprint.ExcludedComponentBytes);
                Assert.Equal(new FileInfo(lease.GgufPath).Length, candidateFootprint.SerializedBytes);
                Assert.True(File.Exists(lease.GgufPath + ".qualification.json"));
            }
            Assert.False(Directory.Exists(lease.LeaseDirectory));
            Assert.True(File.Exists(lease.PrimaryLogPath));

            config.Source.FreezeTensorNames = [name];
            var authoritative = await reader.ReadAsync(config.Source.GgufPath, root, freezeTensorNames: [name]);
            string authoritativeScheme = authoritative.TensorTypes[name];
            config.Source.ExpectedFrozenTensorTypes[name] = authoritativeScheme == "BF16" ? "Q8_0" : "BF16";
            await Assert.ThrowsAsync<InvalidDataException>(() => reader.ReadAsync(config.Source.GgufPath, root));
            config.Source.ExpectedFrozenTensorTypes[name] = authoritativeScheme;
            var nativeMetadata = await reader.ReadAsync(config.Source.GgufPath, root, freezeTensorNames: [name],
                fingerprintProtectedPayloads: false);
            var nativeFootprint = ModelResourceFootprint.MeasureAuthoritativeComponent(
                new FileInfo(config.Source.GgufPath).Length, nativeMetadata, [name]);
            var nativeEvidence = new BenchmarkEvidenceManifest
            {
                ModelSha256 = sourceHash, NativeSourceSha256 = sourceHash, SaveLogits = true
            };
            nativeEvidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(nativeEvidence);
            var nativeBenchmark = new BenchmarkResult
            {
                Evidence = nativeEvidence, ModelSizeBytes = (ulong)nativeFootprint.SerializedBytes
            };
            Assert.Equal(authoritative.ProtectedTensors[name].ByteCount,
                SourcePreservationResourceReceipt.FromAuthoritativeMeasurement(nativeBenchmark, nativeFootprint).PreservedComponentBytes);
            nativeEvidence.ModelSha256 = new string('a', 64);
            Assert.Throws<InvalidDataException>(() =>
                SourcePreservationResourceReceipt.FromAuthoritativeMeasurement(nativeBenchmark, nativeFootprint));
            string immutableOutput = Path.Combine(root, "source-immutable.gguf");
            try
            {
                var immutableFootprint = await quantizer.BuildExportArtifactWithFootprintAsync(
                    HybridQuant.CreatePureBaseline(BaselineQuants.Q4_0), immutableOutput, forceRebuild: true,
                    ct: CancellationToken.None);
                Assert.NotNull(immutableFootprint);
                Assert.Equal(authoritative.ProtectedTensors[name].ByteCount, immutableFootprint.ExcludedComponentBytes);
                Assert.Equal(new FileInfo(immutableOutput).Length, immutableFootprint.SerializedBytes);
                Assert.Equal(immutableFootprint.OptimizationBytes,
                    immutableFootprint.NonComponentTensorPayloadBytes + immutableFootprint.SerializedOverheadBytes);
                var benchmarkEvidence = new BenchmarkEvidenceManifest
                {
                    ModelSha256 = await BenchmarkEvidenceService.HashFileAsync(immutableOutput, CancellationToken.None),
                    NativeSourceSha256 = sourceHash
                };
                benchmarkEvidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(benchmarkEvidence);
                var benchmark = new BenchmarkResult
                {
                    Evidence = benchmarkEvidence,
                    ModelSizeBytes = (ulong)immutableFootprint.SerializedBytes
                };
                var resourceReceipt = SourcePreservationResourceReceipt.FromMeasurement(benchmark, immutableFootprint);
                Assert.True(resourceReceipt.Matches(benchmark));
                var sourcePolicy = new SourceTensorPreservation(sourceHash, [name]);
                Assert.Equal(immutableFootprint, await MeasuredDiscoveryFootprints.CaptureExactSourceAsync(
                    benchmark, immutableOutput, authoritative, sourcePolicy, reader, root, CancellationToken.None));
                Assert.False((resourceReceipt with { PreservedComponentBytes = resourceReceipt.PreservedComponentBytes + 1 }).Matches(benchmark));
                var equivalentEvidence = new BenchmarkEvidenceManifest
                {
                    ModelSha256 = benchmarkEvidence.ModelSha256,
                    NativeSourceSha256 = sourceHash,
                    EquivalentSourceEvidenceHash = benchmarkEvidence.IdentityHash
                };
                equivalentEvidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(equivalentEvidence);
                var equivalent = new BenchmarkResult
                {
                    Evidence = equivalentEvidence,
                    ModelSizeBytes = benchmark.ModelSizeBytes
                };
                Assert.True(resourceReceipt.ForEquivalentMeasurement(benchmark, equivalent).Matches(equivalent));
                equivalentEvidence.EquivalentSourceEvidenceHash = new string('f', 64);
                Assert.Throws<InvalidDataException>(() => resourceReceipt.ForEquivalentMeasurement(benchmark, equivalent));
                benchmarkEvidence.ModelSha256 = new string('a', 64);
                Assert.False(resourceReceipt.Matches(benchmark));
                await Assert.ThrowsAsync<InvalidDataException>(() => MeasuredDiscoveryFootprints.CaptureExactSourceAsync(
                    benchmark, immutableOutput, authoritative, sourcePolicy, reader, root, CancellationToken.None));
                var immutable = await reader.ReadAsync(immutableOutput, root, protectedNames: [name]);
                Assert.Equal(authoritative.ProtectedTensors[name], immutable.ProtectedTensors[name]);
                Assert.Contains(immutable.TensorTypes, pair =>
                    pair.Key.EndsWith(".attn_q.weight", StringComparison.Ordinal) && pair.Value == "Q4_0");
                Assert.True(File.Exists(immutableOutput + ".quantize.log.preservation.json"));
                var carrier = HybridQuant.CreatePureBaseline(BaselineQuants.Q4_0);
                var (authoritativeLease, rehearsalFootprint) = await quantizer.BuildAuthoritativeRehearsalLeaseAsync(
                    carrier, 2L * 1024 * 1024 * 1024, CancellationToken.None);
                await using (authoritativeLease)
                {
                    var staged = await reader.ReadAsync(authoritativeLease.GgufPath, root, protectedNames: [name]);
                    Assert.Equal(authoritative.ProtectedTensors[name], staged.ProtectedTensors[name]);
                    Assert.Equal(immutableFootprint, rehearsalFootprint);
                }
                Assert.False(Directory.Exists(authoritativeLease.LeaseDirectory));
                Assert.True(File.Exists(authoritativeLease.PrimaryLogPath));
                config.Discovery.ExcludeExactSourceComponent = true;
                string manifestPath = await new CloneConfigManifestGenerationService(quantizer).GenerateAsync(root,
                [
                    new ExportedArtifactRecord
                    {
                        Snapshot = new() { Quant = carrier, Config = (TensorConfig)carrier, Kld = 0, Ppl = 1 },
                        FileName = Path.GetFileName(immutableOutput),
                        FullPath = immutableOutput,
                        DisplayName = "Fixture Q4_0",
                        ActualSizeBytes = (ulong)immutableFootprint.SerializedBytes,
                        SourcePreservationFootprint = immutableFootprint
                    }
                ]);
                var manifest = JsonSerializer.Deserialize<MagicQuantCloneManifest>(await File.ReadAllTextAsync(manifestPath));
                var artifact = Assert.Single(manifest!.Artifacts);
                using var components = JsonDocument.Parse(await File.ReadAllTextAsync(
                    Path.Combine(Path.GetDirectoryName(manifestPath)!, MagicQuantManifestPathService.ComponentsFileName)));
                Assert.Equal(sourceHash, components.RootElement.GetProperty("AuthoritativeSourceSha256").GetString());
                Assert.Equal(immutableFootprint.ExcludedComponentBytes,
                    components.RootElement.GetProperty("EncodedComponentBytes").GetInt64());
                Assert.Empty(components.RootElement.GetProperty("Alternatives").EnumerateArray());
                Assert.Equal(immutableFootprint.ExcludedComponentBytes,
                    artifact.SourcePreservationFootprint!.Value.GetProperty("ExcludedComponentBytes").GetInt64());
                RepositoryCloneManifestService.VerifySourcePreservation(
                    artifact.SourcePreservation!, sourceHash, Config.FreezeTensorNames);
                string clone = Path.Combine(root, "reconstructed.gguf");
                try
                {
                    await quantizer.BuildExportArtifactFromExactTensorMapAsync(artifact.TensorTypes, clone, artifact.BaseQuant);
                    var rebuilt = await reader.ReadAsync(clone, root, protectedNames: [name]);
                    Assert.Equal(immutable.ProtectedTensors[name], rebuilt.ProtectedTensors[name]);
                    Assert.Equal(immutable.TensorTypes.OrderBy(x => x.Key), rebuilt.TensorTypes.OrderBy(x => x.Key));
                }
                finally { File.Delete(clone); }
            }
            finally
            {
                File.Delete(immutableOutput);
            }
        }
        finally
        {
            Config.Load(previous);
            Cache.ScratchRoots = oldScratch;
            (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin) = oldPaths;
        }
    }
}
