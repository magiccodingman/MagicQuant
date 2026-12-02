using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PackedSourceFactAttribute : FactAttribute
{
    public PackedSourceFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("MQ_SMOKE_PACKED_SOURCE") == null)
            Skip = "Set MQ_SMOKE_PACKED_SOURCE and the prepared runtime and llamacpp binary paths.";
    }
}

public sealed class PackedSourceSmokeTests
{
    [PackedSourceFact]
    public async Task Protected_packed_payload_survives_export_and_exact_clone()
    {
        string Required(string name) => Environment.GetEnvironmentVariable(name)
            ?? throw new InvalidOperationException($"Missing {name}.");
        var previous = Config.Current;
        var oldPaths = (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin);
        string root = Path.Combine(Required("MQ_SMOKE_OUTPUT"), "packed-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var config = MagicQuantYamlConfig.CreateDefault();
            config.Source.GgufPath = Required("MQ_SMOKE_PACKED_SOURCE");
            config.Source.FreezeFormats = ["NVFP4"];
            config.Discovery.AnchorBaseline = "Q4_0";
            Config.Load(config);
            Cache.ModelDirectory = root;
            Cache.ModelMagicQuantDirectory = Path.Combine(root, "MagicQuant");
            Cache.MagicQuantDirectory = Required("MQ_SMOKE_RUNTIME_ROOT");
            Cache.LlamaBin = Required("MQ_SMOKE_LLAMA_BIN");

            var python = new PythonManager(Cache.MagicQuantDirectory);
            var quantizer = new QuantizationService(new BenchmarkService(python));
            var reader = new GgufMetadataReader(python);
            var source = await reader.ReadAsync(config.Source.GgufPath, root, freezeFormats: Config.FreezeFormats);
            Assert.Contains(source.ProtectedTensors.Values, tensor => tensor.Scheme == "NVFP4");
            Assert.True(source.HasUnprotectedMultidimensionalTensors);
            var allWeights = await reader.ReadAsync(config.Source.GgufPath, root, freezeFormats: ["NVFP4", "BF16"]);
            Assert.True(allWeights.ProtectedTensors.Count < allWeights.TensorNames.Count);
            Assert.False(allWeights.HasUnprotectedMultidimensionalTensors);
            string export = Path.Combine(root, "export.gguf");
            await quantizer.BuildExportArtifactAsync(HybridQuant.CreatePureBaseline(BaselineQuants.DiscoveryAnchor), export);
            var exported = await reader.ReadAsync(export, root, protectedNames: source.ProtectedTensors.Keys);
            Assert.Equal(source.ProtectedTensors.OrderBy(x => x.Key), exported.ProtectedTensors.OrderBy(x => x.Key));

            string clone = Path.Combine(root, "clone.gguf");
            await quantizer.BuildExportArtifactFromExactTensorMapAsync(exported.TensorTypes, clone, "Q4_0");
            var cloned = await reader.ReadAsync(clone, root, protectedNames: source.ProtectedTensors.Keys);
            Assert.Equal(source.ProtectedTensors.OrderBy(x => x.Key), cloned.ProtectedTensors.OrderBy(x => x.Key));

            var cloneBuilder = new CloneManifestTensorMapBuildService(quantizer, new ImatrixService());
            string subset = Path.Combine(root, "subset.gguf");
            var inherited = await cloneBuilder.BuildAsync(
                new Dictionary<string, string> { ["token_embd.weight"] = exported.TensorTypes["token_embd.weight"] },
                subset, "Q4_0", allowMissingManifestTensors: true);
            Assert.True(inherited.UsedManifestSubset);
            var subsetMetadata = await reader.ReadAsync(subset, root, protectedNames: source.ProtectedTensors.Keys);
            Assert.Equal(source.ProtectedTensors.OrderBy(x => x.Key), subsetMetadata.ProtectedTensors.OrderBy(x => x.Key));

            string packedName = source.ProtectedTensors.First(x => x.Value.Scheme == "NVFP4").Key;
            foreach (string forbidden in new[] { "Q8_0", "IQ3_S" })
            {
                exported.TensorTypes[packedName] = forbidden;
                string violation = Path.Combine(root, "violation.gguf");
                var error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
                    quantizer.BuildExportArtifactFromExactTensorMapAsync(exported.TensorTypes, violation, "Q4_0"));
                Assert.Contains("changes protected tensor", error.Message);
                Assert.False(File.Exists(violation));
            }
        }
        finally
        {
            Config.Load(previous);
            (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin) = oldPaths;
        }
    }
}
