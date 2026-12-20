using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PackedSourceFactAttribute : FactAttribute
{
    public PackedSourceFactAttribute(bool requiresModel = true)
    {
        if (Environment.GetEnvironmentVariable("MQ_SMOKE_RUNTIME_ROOT") == null ||
            Environment.GetEnvironmentVariable("MQ_SMOKE_OUTPUT") == null)
            Skip = "Set MQ_SMOKE_RUNTIME_ROOT and MQ_SMOKE_OUTPUT for GGUF fixtures.";
        else if (requiresModel && (Environment.GetEnvironmentVariable("MQ_SMOKE_PACKED_SOURCE") == null ||
                                  Environment.GetEnvironmentVariable("MQ_SMOKE_LLAMA_BIN") == null))
            Skip = "Set MQ_SMOKE_PACKED_SOURCE and MQ_SMOKE_LLAMA_BIN for the prepared-model build.";
    }
}

public sealed class ScaledNvfp4FactAttribute : FactAttribute
{
    public ScaledNvfp4FactAttribute()
    {
        if (new[] { "MQ_SMOKE_RUNTIME_ROOT", "MQ_SMOKE_OUTPUT", "MQ_SMOKE_LLAMA_BIN", "MQ_SMOKE_SCALED_SOURCE" }
            .Any(name => string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(name))))
            Skip = "Requires the isolated scaled NVFP4 CPU fixture and pinned native tools.";
    }
}

public sealed class PackedSourceSmokeTests
{
    [ScaledNvfp4Fact]
    public async Task Competitive_replay_keeps_scaled_nvfp4_companions_in_native_and_graph_outputs()
    {
        const string changed = "blk.0.ffn_down.weight";
        const string unchanged = "blk.0.ffn_up.weight";
        string Required(string name) => Environment.GetEnvironmentVariable(name)!;
        var previous = Config.Current;
        var oldPaths = (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin);
        string root = Path.Combine(Required("MQ_SMOKE_OUTPUT"), "scaled-nvfp4-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var config = MagicQuantYamlConfig.CreateDefault();
            config.Source.GgufPath = Required("MQ_SMOKE_SCALED_SOURCE");
            config.Source.FreezeFormats = ["NVFP4"];
            config.Source.FreezeTensorNames = ["token_embd.weight"];
            config.Flags.UseImatrix = false;
            Config.Load(config);
            Cache.ModelDirectory = root;
            Cache.ModelMagicQuantDirectory = Path.Combine(root, "MagicQuant");
            Cache.MagicQuantDirectory = Required("MQ_SMOKE_RUNTIME_ROOT");
            Cache.LlamaBin = Required("MQ_SMOKE_LLAMA_BIN");
            var python = new PythonManager(Cache.MagicQuantDirectory);
            var reader = new GgufMetadataReader(python);
            var source = await reader.ReadAsync(config.Source.GgufPath, root, freezeFormats: Config.FreezeFormats,
                freezeTensorNames: Config.FreezeTensorNames, fingerprintMetadata: true);
            var original = await TensorInventorySourceReader.ReadAsync(config.Source.GgufPath, source, default);
            Assert.Equal("NVFP4", source.TensorTypes[changed]);
            Assert.Equal("NVFP4", source.TensorTypes[unchanged]);
            var quantizer = new QuantizationService(new BenchmarkService(python));
            string preserved = Path.Combine(root, "preserved.gguf");
            await quantizer.BuildExportArtifactFromExactTensorMapAsync(source.TensorTypes, preserved, "Q3_K_M");
            var preservedMetadata = await reader.ReadAsync(preserved, root, protectedNames: source.ProtectedTensors.Keys);
            QuantizationService.EnsureProtectedOutputMatches(source, preservedMetadata);

            var types = new Dictionary<string, string>(source.TensorTypes, StringComparer.Ordinal) { [changed] = "Q3_K" };
            long bytes = SourceRelativeRecipePolicy.ProjectEncodedBytes(source, changed, "Q3_K")!.Value;
            var replay = new MagicQuant.Models.CompetitiveSourceReplay(original.Sha256,
                new Dictionary<string, MagicQuant.Models.CompetitiveTensorLayout> { [changed] = new("NVFP4", "Q3_K", bytes) },
                ["fixture|competitive-native-v1"]);
            var retainedNames = source.ProtectedTensors.Keys.Where(name => name != changed).ToArray();

            string native = Path.Combine(root, "native.gguf");
            await quantizer.BuildExportArtifactFromExactTensorMapAsync(types, native, "Q3_K_M", competitiveReplay: replay);
            string inventory = Path.Combine(root, "inventory");
            var store = new TensorInventoryStore(Path.Combine(inventory, "tensor-inventory.sqlite"));
            var indexed = await new TensorInventoryIngestion(reader, store).RegisterLocalAsync(
                config.Source.GgufPath, revision: null, root, default);
            quantizer.ConfigureTensorGraph(store, indexed, inventory);
            string graph = Path.Combine(root, "graph.gguf");
            await quantizer.BuildExportArtifactFromExactTensorMapAsync(types, graph, "Q3_K_M", competitiveReplay: replay);
            Assert.True(File.Exists(graph + ".quantize.log.tensor-graph.json"));
            Assert.Equal(1, store.CountEncodedPayloads().Tensors);

            foreach (string result in new[] { native, graph })
            {
                var output = await reader.ReadAsync(result, root, protectedNames: retainedNames);
                Assert.Equal(types.OrderBy(pair => pair.Key), output.TensorTypes.OrderBy(pair => pair.Key));
                Assert.Equal(bytes, output.TensorPayloadBytes[changed]);
                Assert.All(retainedNames, name => Assert.Equal(source.ProtectedTensors[name], output.ProtectedTensors[name]));
                var options = await reader.ReadAsync(result, root, protectedNames: source.ProtectedTensors.Keys,
                    fingerprintProtectedPayloads: false, readProtectedOptions: true);
                Assert.True(System.Text.Json.JsonElement.DeepEquals(source.ProtectedOptions, options.ProtectedOptions));
            }
            var nativeInventory = await TensorInventorySourceReader.ReadAsync(native, await reader.ReadAsync(native, root), default);
            var graphInventory = await TensorInventorySourceReader.ReadAsync(graph, await reader.ReadAsync(graph, root), default);
            Assert.Equal(nativeInventory.Tensors.Single(item => item.Name == changed).Sha256,
                graphInventory.Tensors.Single(item => item.Name == changed).Sha256);
        }
        finally
        {
            Config.Load(previous);
            (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin) = oldPaths;
        }
    }

    [PackedSourceFact(requiresModel: false)]
    public async Task Default_tokenizer_directory_matches_ordinary_metadata_fingerprints()
    {
        string root = Path.Combine(Environment.GetEnvironmentVariable("MQ_SMOKE_OUTPUT")!, $"tokenizer-fixture-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        string path = Path.Combine(root, "tokenizer.gguf");
        string script = Path.Combine(root, "fixture.py");
        await File.WriteAllTextAsync(script, """
            import sys
            import gguf
            import numpy as np

            writer = gguf.GGUFWriter(sys.argv[1], "llama")
            writer.add_token_list(["<s>", "a", "é"])
            writer.add_token_scores([0., 1., -1.])
            writer.add_token_types([3, 1, 1])
            writer.add_token_merges(["a é"])
            writer.add_tensor("token_embd.weight", np.ones((3, 32), dtype=np.float16))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            """);
        var previous = Config.Current;
        try
        {
            var python = new PythonManager(Environment.GetEnvironmentVariable("MQ_SMOKE_RUNTIME_ROOT")!);
            await python.RunPythonScriptAsync(script, [path]);
            var config = MagicQuantYamlConfig.CreateDefault();
            Assert.True(config.Source.FastTokenizerDirectory);
            Config.Load(config);
            var reader = new GgufMetadataReader(python);
            var fast = await reader.ReadAsync(path, root, fingerprintMetadata: true, reuseUnchangedDirectory: true);
            config.Source.FastTokenizerDirectory = false;
            var ordinary = await reader.ReadAsync(path, root, fingerprintMetadata: true, reuseUnchangedDirectory: true);
            Assert.NotNull(fast.MetadataSha256);
            Assert.Equal(ordinary.MetadataSha256, fast.MetadataSha256);
            Assert.Equal(ordinary.TensorTypes, fast.TensorTypes);
            Assert.Equal(ordinary.TensorPayloadOffsets, fast.TensorPayloadOffsets);
        }
        finally
        {
            Config.Load(previous);
            Directory.Delete(root, recursive: true);
        }
    }

    [PackedSourceFact(requiresModel: false)]
    public async Task Mixed_packed_formats_protect_companions_and_reject_ambiguous_metadata()
    {
        var python = new PythonManager(Environment.GetEnvironmentVariable("MQ_SMOKE_RUNTIME_ROOT")!);
        string root = Path.Combine(Environment.GetEnvironmentVariable("MQ_SMOKE_OUTPUT")!, $"packed-fixture-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        string script = Path.Combine(root, "fixture.py");
        await File.WriteAllTextAsync(script, """
            import sys
            from pathlib import Path
            import gguf
            import numpy as np

            root = Path(sys.argv[1])
            first = "blk.0.attn_q.weight"
            second = "blk.1.attn_q.weight"
            for name, scalar, flags, names in [
                ("source", 1., [True, False], [first, second]),
                ("scale", 2., [True, False], [first, second]),
                ("options", 1., [False, False], [first, second]),
                ("ambiguous", 1., [True, False], [first, first]),
            ]:
                writer = gguf.GGUFWriter(root / (name + ".gguf"), "llama")
                writer.add_tensor(first, np.arange(17, dtype=np.uint8).reshape(1, 17),
                                  raw_dtype=gguf.GGMLQuantizationType.MXFP4)
                writer.add_tensor(second, np.arange(36, dtype=np.uint8).reshape(1, 36),
                                  raw_dtype=gguf.GGMLQuantizationType.NVFP4)
                writer.add_tensor("blk.1.attn_q.input_scale", np.array([scalar], dtype=np.float32))
                writer.add_tensor("blk.2.attn_q.weight", np.ones((1, 64), dtype=np.float16))
                writer.add_tensor("blk.3.attn_q.weight", np.arange(18, dtype=np.uint8).reshape(1, 18),
                                  raw_dtype=gguf.GGMLQuantizationType.Q4_0)
                writer.add_tensor_extra_prec_a4(names, flags)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
            """);
        await python.RunPythonScriptAsync(script, [root]);
        var reader = new GgufMetadataReader(python);
        Task<GgufTensorReadResult> Read(string name, params string[] formats) =>
            reader.ReadAsync(Path.Combine(root, name + ".gguf"), root, freezeFormats: formats);
        var expected = await Read("source", "NVFP4", "MXFP4");
        Assert.Equal(3, expected.ProtectedTensors.Count);
        var store = new TensorInventoryStore(Path.Combine(root, "inventory.sqlite"));
        var source = await TensorInventorySourceReader.ReadAsync(Path.Combine(root, "source.gguf"), expected);
        store.RegisterSource(source, "packed test source");
        var recipe = store.ComposeRecipe(source.Sha256, new Dictionary<string, string>(), expected.ProtectedTensors.Keys.ToHashSet());
        var exported = await new TensorRecipeExporter(python, store).ExportWithMetadataAsync(
            recipe.Sha256, Path.Combine(root, "reconstructed.gguf"), root, default,
            scratchWriterHeld: false, expectedArtifactSha256: null, nativeMetadata: null,
            protectedNames: expected.ProtectedTensors.Keys);
        QuantizationService.EnsureProtectedOutputMatches(expected, exported.Metadata);
        var independent = await Read("reconstructed", "NVFP4", "MXFP4");
        QuantizationService.EnsureProtectedOutputMatches(independent, exported.Metadata);

        Assert.True(expected.HasUnprotectedMultidimensionalTensors);
        Assert.Empty((await Read("source", "Q8_0")).ProtectedTensors);
        Assert.False((await Read("source", "NVFP4", "MXFP4", "F16", "Q4_0")).HasUnprotectedMultidimensionalTensors);
        var selective = await Read("source", "Q4_0");
        Assert.Single(selective.ProtectedTensors);
        Assert.True(selective.HasUnprotectedMultidimensionalTensors);
        var overrides = new List<QuantizationService.ConcreteTensorOverride>
        {
            new() { TensorName = "blk.3.attn_q.weight", SchemeName = "Q8_0" },
            new() { TensorName = "blk.2.attn_q.weight", SchemeName = "Q4_0" }
        };
        QuantizationService.ApplyProtectedOverrides(selective.ProtectedTensors, overrides, exact: false);
        Assert.Equal("Q4_0", overrides.Single(x => x.IsProtected).SchemeName);
        var eligible = overrides.Single(x => !x.IsProtected);
        Assert.Equal("blk.2.attn_q.weight", eligible.TensorName);
        Assert.Equal("Q4_0", eligible.SchemeName);
        var modifiedScale = await Read("scale", "NVFP4", "MXFP4");
        var modifiedOptions = await Read("options", "NVFP4", "MXFP4");
        Assert.Throws<InvalidOperationException>(() => QuantizationService.EnsureProtectedOutputMatches(expected, modifiedScale));
        Assert.Throws<InvalidOperationException>(() => QuantizationService.EnsureProtectedOutputMatches(expected, modifiedOptions));
        await Assert.ThrowsAsync<InvalidOperationException>(() => Read("ambiguous", "NVFP4", "MXFP4"));
    }

    [PackedSourceFact(requiresModel: false)]
    public async Task Reused_metadata_is_detached_and_invalidated_after_same_size_edit()
    {
        var python = new PythonManager(Environment.GetEnvironmentVariable("MQ_SMOKE_RUNTIME_ROOT")!);
        string root = Path.Combine(Environment.GetEnvironmentVariable("MQ_SMOKE_OUTPUT")!, $"directory-fixture-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        string script = Path.Combine(root, "fixture.py");
        string reusedSource = Path.Combine(root, "source.gguf");
        await File.WriteAllTextAsync(script, """
            import sys
            import gguf
            import numpy as np

            writer = gguf.GGUFWriter(sys.argv[1], "llama")
            writer.add_tensor("blk.1.attn_q.weight", np.ones((1, 64), dtype=np.float16))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            """);
        await python.RunPythonScriptAsync(script, [reusedSource]);
        var reader = new GgufMetadataReader(python);
        Task<GgufTensorReadResult> ReadDirectory() =>
            reader.ReadAsync(reusedSource, root, fingerprintProtectedPayloads: false, reuseUnchangedDirectory: true);
        var original = await ReadDirectory();
        Assert.Contains("blk.1.attn_q.weight", original.TensorTypes.Keys);
        original.TensorTypes.Clear();
        Assert.Contains("blk.1.attn_q.weight", (await ReadDirectory()).TensorTypes.Keys);
        var mtime = File.GetLastWriteTimeUtc(reusedSource);
        byte[] directoryBytes = await File.ReadAllBytesAsync(reusedSource);
        int nameOffset = directoryBytes.AsSpan().LastIndexOf("blk.1.attn_q.weight"u8);
        Assert.True(nameOffset >= 0);
        directoryBytes[nameOffset + 4] = (byte)'9';
        await File.WriteAllBytesAsync(reusedSource, directoryBytes);
        File.SetLastWriteTimeUtc(reusedSource, mtime);
        Assert.DoesNotContain("blk.1.attn_q.weight", (await ReadDirectory()).TensorTypes.Keys);
    }

    [PackedSourceFact]
    public async Task Production_clone_constructs_a_cold_recipe_then_reuses_verified_payloads()
    {
        string Required(string name) => Environment.GetEnvironmentVariable(name)
            ?? throw new InvalidOperationException($"Missing {name}.");
        var previous = Config.Current;
        var oldPaths = (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin);
        string root = Path.Combine(Required("MQ_SMOKE_OUTPUT"), "cold-graph-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var config = MagicQuantYamlConfig.CreateDefault();
            config.Source.GgufPath = Required("MQ_SMOKE_PACKED_SOURCE");
            config.Source.FreezeTensorNames = ["token_embd.weight"];
            config.Flags.UseImatrix = false;
            Config.Load(config);
            Cache.ModelDirectory = root;
            Cache.ModelMagicQuantDirectory = Path.Combine(root, "MagicQuant");
            Cache.MagicQuantDirectory = Required("MQ_SMOKE_RUNTIME_ROOT");
            Cache.LlamaBin = Required("MQ_SMOKE_LLAMA_BIN");
            var python = new PythonManager(Cache.MagicQuantDirectory);
            var reader = new GgufMetadataReader(python);
            string inventoryDirectory = Path.Combine(root, "inventory");
            var store = new TensorInventoryStore(Path.Combine(inventoryDirectory, "tensor-inventory.sqlite"));
            var source = await new TensorInventoryIngestion(reader, store).RegisterLocalAsync(
                config.Source.GgufPath, revision: null, root, default);
            var quantizer = new QuantizationService(new BenchmarkService(python));
            quantizer.ConfigureTensorGraph(store, source, inventoryDirectory);
            var types = source.Tensors.ToDictionary(tensor => tensor.Name, tensor => tensor.Type);
            types["blk.0.attn_q.weight"] = "IQ4_NL";
            types["blk.0.attn_k.weight"] = "IQ3_S";

            string cold = Path.Combine(root, "cold.gguf");
            await quantizer.BuildExportArtifactFromExactTensorMapAsync(types, cold, "Q4_K_M", forceRebuild: true);
            Assert.True(File.Exists(cold + ".quantize.log.tensor-graph.json"));
            var (coldContracts, coldBytes) = store.CountEncodedPayloads();
            Assert.Equal(2, coldContracts);
            Assert.True(coldBytes > 0);

            // A new recipe with different source-to-target assignments reuses
            // both known tensor encodings and contributes only its new extent.
            types["blk.0.attn_v.weight"] = "Q4_K";
            string next = Path.Combine(root, "next.gguf");
            await quantizer.BuildExportArtifactFromExactTensorMapAsync(types, next, "Q4_K_M", forceRebuild: true);
            Assert.True(File.Exists(next + ".quantize.log.tensor-graph.json"));
            var afterNew = store.CountEncodedPayloads();
            Assert.Equal(3, afterNew.Tensors);
            var warmQuantizer = new QuantizationService(new BenchmarkService(python));
            warmQuantizer.ConfigureTensorGraph(store, source, inventoryDirectory);
            string warm = Path.Combine(root, "warm.gguf");
            await warmQuantizer.BuildExportArtifactFromExactTensorMapAsync(types, warm, "Q4_K_M", forceRebuild: true);
            Assert.True(File.Exists(warm + ".quantize.log.tensor-graph.json"));
            Assert.Equal(afterNew, store.CountEncodedPayloads());
            Assert.Equal(await BenchmarkEvidenceService.HashGraphInputAsync(next, default),
                await BenchmarkEvidenceService.HashGraphInputAsync(warm, default));

            var protectedSource = await reader.ReadAsync(source.Path, root, freezeTensorNames: Config.FreezeTensorNames);
            var protectedOutput = await reader.ReadAsync(warm, root, protectedNames: protectedSource.ProtectedTensors.Keys);
            QuantizationService.EnsureProtectedOutputMatches(protectedSource, protectedOutput);
        }
        finally
        {
            Config.Load(previous);
            (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin) = oldPaths;
        }
    }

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
            var inventory = await reader.ReadAsync(config.Source.GgufPath, root,
                freezeFormats: Config.FreezeFormats, fingerprintProtectedPayloads: false);
            Assert.Equal(source.ProtectedTensors.Keys.Order(), inventory.ProtectedTensors.Keys.Order());
            Assert.All(inventory.ProtectedTensors.Values, tensor => Assert.Empty(tensor.Sha256));
            Assert.Throws<InvalidOperationException>(() =>
                QuantizationService.EnsureProtectedOutputMatches(inventory, inventory));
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

            await File.WriteAllTextAsync(export, "stale bytes with a success marker");
            Assert.True(File.Exists(export + ".success.json"));
            await quantizer.BuildExportArtifactAsync(HybridQuant.CreatePureBaseline(BaselineQuants.DiscoveryAnchor), export);
            var repaired = await reader.ReadAsync(export, root, protectedNames: source.ProtectedTensors.Keys);
            QuantizationService.EnsureProtectedOutputMatches(source, repaired);
        }
        finally
        {
            Config.Load(previous);
            (Cache.ModelDirectory, Cache.ModelMagicQuantDirectory, Cache.MagicQuantDirectory, Cache.LlamaBin) = oldPaths;
        }
    }
}
