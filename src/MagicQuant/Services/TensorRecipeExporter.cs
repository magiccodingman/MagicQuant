using System.Reflection;
using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed record TensorRecipeLayout(long SerializedBytes, long TensorPayloadBytes, string? ProjectedMetadataSha256 = null, long AlignedHeaderBytes = 0, int Alignment = 0);
internal sealed record NativeTensorMetadata(string Path, string Sha256);

internal sealed class TensorRecipeExporter(PythonManager python, TensorInventoryStore store)
{
    public async Task<IndexedTensorSource> ExportAsync(string recipeSha256, string outputPath, string workingDirectory,
        CancellationToken ct, bool scratchWriterHeld = false, string? expectedArtifactSha256 = null,
        NativeTensorMetadata? nativeMetadata = null) =>
        (await ExportCoreAsync(recipeSha256, outputPath, workingDirectory, ct, scratchWriterHeld,
            expectedArtifactSha256, nativeMetadata, fingerprintMetadata: false)).Artifact;

    internal Task<(IndexedTensorSource Artifact, GgufTensorReadResult Metadata)> ExportWithMetadataAsync(
        string recipeSha256, string outputPath, string workingDirectory, CancellationToken ct,
        bool scratchWriterHeld, string? expectedArtifactSha256, NativeTensorMetadata? nativeMetadata,
        IReadOnlyCollection<string>? protectedNames) =>
        ExportCoreAsync(recipeSha256, outputPath, workingDirectory, ct, scratchWriterHeld,
            expectedArtifactSha256, nativeMetadata, fingerprintMetadata: true, protectedNames);

    private async Task<(IndexedTensorSource Artifact, GgufTensorReadResult Metadata)> ExportCoreAsync(
        string recipeSha256, string outputPath, string workingDirectory, CancellationToken ct, bool scratchWriterHeld,
        string? expectedArtifactSha256, NativeTensorMetadata? nativeMetadata, bool fingerprintMetadata,
        IReadOnlyCollection<string>? protectedNames = null)
    {
        using var trace = PipelineTrace.Begin("graph.standalone-export");
        using var claim = scratchWriterHeld ? null : await ScratchDeviceWriterLease.AcquireAsync(
            Path.GetDirectoryName(Path.GetFullPath(outputPath))!, ct);
        var result = await WriteAsync(ResolveRecipe(recipeSha256), outputPath, workingDirectory, pack: false, ct,
            expectedArtifactSha256, nativeMetadata, fingerprintMetadata, protectedNames);
        trace?.SetOutcome(new { recipe = recipeSha256, bytes = result.Artifact.Length });
        return result;
    }

    public async Task<TensorRecipeLayout> MeasureLayoutAsync(string recipeSha256, string workingDirectory,
        CancellationToken ct, NativeTensorMetadata? nativeMetadata = null)
    {
        var recipe = ResolveRecipe(recipeSha256);
        if (nativeMetadata != null &&
            await BenchmarkEvidenceService.HashGraphInputAsync(nativeMetadata.Path, ct) != nativeMetadata.Sha256)
            throw new InvalidDataException("Native header changed before layout projection.");
        if (nativeMetadata != null && HistoricalGraphPlans.Layout(recipe, nativeMetadata.Sha256) is { } retained)
            return retained;
        return await DerivedEvidenceCache.GetAsync("recipe-layout-v1",
            new { recipe.Sha256, recipe.DirectorySha256, Header = nativeMetadata?.Sha256 },
            () => ProjectLayoutAsync(recipe, workingDirectory, ct, nativeMetadata), ct);
    }

    private async Task<TensorRecipeLayout> ProjectLayoutAsync(TensorRecipe recipe, string workingDirectory,
        CancellationToken ct, NativeTensorMetadata? nativeMetadata)
    {
        using var trace = PipelineTrace.Begin("graph.measure-layout");
        Directory.CreateDirectory(workingDirectory);
        string prefix = Path.Combine(workingDirectory, $"recipe-layout-{Guid.NewGuid():N}");
        string header = prefix + ".gguf";
        string measurement = prefix + ".json";
        try
        {
            string primary = LocatePrimary(store, recipe);
            var sources = recipe.Entries.ToDictionary(entry => entry.TensorName, _ => primary, StringComparer.Ordinal);
            var lengths = recipe.Entries.ToDictionary(entry => entry.TensorName, entry => entry.Length, StringComparer.Ordinal);
            var shapes = recipe.Entries.ToDictionary(entry => entry.TensorName, entry => entry.Shape, StringComparer.Ordinal);
            await RunWriterAsync(primary, recipe.DirectorySha256, sources, header, workingDirectory,
                pack: false, measurement, ct, indexedLengths: lengths, nativeMetadata: nativeMetadata, indexedShapes: shapes);
            await using var report = File.OpenRead(measurement);
            var layout = await JsonSerializer.DeserializeAsync<TensorRecipeLayout>(report, cancellationToken: ct);
            if (layout == null || layout.TensorPayloadBytes != recipe.Entries.Sum(entry => entry.Length) ||
                layout.SerializedBytes <= layout.TensorPayloadBytes)
                throw new InvalidDataException("Serialized layout is inconsistent with the recipe inventory.");
            return layout;
        }
        finally
        {
            File.Delete(header);
            File.Delete(measurement);
        }
    }

    public async Task<IndexedTensorSource> RetainPackAsync(string recipeSha256, IReadOnlySet<string> tensorNames,
        string packDirectory, string workingDirectory, CancellationToken ct)
    {
        var pack = SelectPack(ResolveRecipe(recipeSha256), tensorNames);
        byte[] identity = JsonSerializer.SerializeToUtf8Bytes(new
        {
            Version = 1, pack.DirectorySha256,
            Entries = pack.Entries.Select(entry => new
            {
                entry.TensorName, entry.Type, entry.Shape, entry.Length, entry.PayloadSha256,
            }),
        });
        string key = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(identity));
        Directory.CreateDirectory(packDirectory);
        string output = Path.GetFullPath(Path.Combine(packDirectory, key + ".gguf"));
        IndexedTensorSource written;
        if (!File.Exists(output))
        {
            try
            {
                written = (await WriteAsync(pack, output, workingDirectory, pack: true, ct)).Artifact;
            }
            catch (IOException) when (File.Exists(output))
            {
                written = await ReadPackAsync(pack, output, workingDirectory, ct);
            }
        }
        else
        {
            written = await ReadPackAsync(pack, output, workingDirectory, ct);
        }
        ct.ThrowIfCancellationRequested();
        store.RegisterSource(written, $"recipe-pack:{key}");
        return written;
    }

    internal async Task<IndexedTensorSource> WriteUnretainedPackAsync(string recipeSha256, IReadOnlySet<string> tensorNames,
        string output, string workingDirectory, CancellationToken ct) =>
        (await WriteAsync(SelectPack(ResolveRecipe(recipeSha256), tensorNames), output, workingDirectory, pack: true, ct)).Artifact;

    private static TensorRecipe SelectPack(TensorRecipe recipe, IReadOnlySet<string> names)
    {
        var entries = recipe.Entries.Where(entry => names.Contains(entry.TensorName)).ToArray();
        if (entries.Length == 0 || entries.Length != names.Count || entries.Length >= recipe.Entries.Count)
            throw new InvalidDataException("A pack requires a nonempty proper subset of recipe tensor names.");
        return recipe with { Entries = entries };
    }

    private TensorRecipe ResolveRecipe(string sha256) =>
        store.ReadRecipe(sha256) ?? throw new InvalidDataException("Unknown inventory recipe.");

    private async Task<IndexedTensorSource> ReadPackAsync(TensorRecipe pack, string path,
        string workingDirectory, CancellationToken ct)
    {
        var metadata = await new GgufMetadataReader(python).ReadAsync(path, workingDirectory, ct,
            fingerprintProtectedPayloads: false);
        var indexed = await TensorInventorySourceReader.ReadAsync(path, metadata, ct);
        VerifyPayloads(pack, indexed);
        return indexed;
    }

    internal async Task<(IndexedTensorSource Artifact, GgufTensorReadResult Metadata)> WriteAsync(TensorRecipe recipe,
        string outputPath, string workingDirectory, bool pack, CancellationToken ct, string? expectedArtifactSha256 = null,
        NativeTensorMetadata? nativeMetadata = null, bool fingerprintMetadata = false,
        IReadOnlyCollection<string>? protectedNames = null)
    {
        outputPath = Path.GetFullPath(outputPath);
        if (File.Exists(outputPath))
            throw new IOException($"Output GGUF already exists: {outputPath}");

        string outputDirectory = Path.GetDirectoryName(outputPath)!;
        if (!Directory.Exists(outputDirectory))
            throw new DirectoryNotFoundException($"Export output directory does not exist: {outputDirectory}");
        string stage = Path.Combine(outputDirectory, $".{Guid.NewGuid():N}.partial.gguf");
        try
        {
            using (var write = PipelineTrace.Begin("graph.standalone-write"))
            {
                await RunWriterAsync(recipe, stage, workingDirectory, pack, measurement: null, ct, nativeMetadata);
                write?.SetOutcome(new { bytes = new FileInfo(stage).Length, pack });
            }

            GgufTensorReadResult metadata;
            IndexedTensorSource verified;
            using (var verify = PipelineTrace.Begin("graph.standalone-readback"))
            {
                metadata = await new GgufMetadataReader(python).ReadAsync(stage, workingDirectory, ct,
                    protectedNames: protectedNames, fingerprintProtectedPayloads: false,
                    fingerprintMetadata: fingerprintMetadata, readProtectedOptions: protectedNames is { Count: > 0 });
                verified = await TensorInventorySourceReader.ReadAsync(stage, metadata, ct);
                VerifyPayloads(recipe, verified);
                if (protectedNames is { Count: > 0 })
                    PopulateProtectedReadback(metadata, verified, protectedNames);
                if (expectedArtifactSha256 != null && verified.Sha256 != expectedArtifactSha256)
                    throw new InvalidDataException("Graph reconstruction differs from the qualified standalone artifact.");
                verify?.SetOutcome(new { bytes = verified.Length, pack });
            }

            ct.ThrowIfCancellationRequested();
            using (PipelineTrace.Begin("graph.standalone-publish"))
                File.Move(stage, outputPath, overwrite: false);
            return (verified with { Path = outputPath }, metadata);
        }
        finally
        {
            File.Delete(stage);
        }
    }

    private async Task RunWriterAsync(TensorRecipe recipe, string stage, string workingDirectory,
        bool pack, string? measurement, CancellationToken ct, NativeTensorMetadata? nativeMetadata)
    {
        string primary = LocatePrimary(store, recipe);
        var sources = new Dictionary<string, string>(StringComparer.Ordinal);
        var donors = store.LocateRecipeDonors(recipe);
        var verifiedDirectories = new HashSet<(string Path, string SourceSha256, DateTime LastWriteUtc)>();
        var donorStamps = new Dictionary<(string Path, string SourceSha256), string?>();
        foreach (var entry in recipe.Entries)
        {
            ct.ThrowIfCancellationRequested();
            if (entry.BackingSourceSha256 == recipe.PrimarySourceSha256)
            {
                sources.Add(entry.TensorName, primary);
                continue;
            }

            var locations = donors[entry.TensorName].Where(IsLive)
                .DistinctBy(item => (item.Path, item.SourceSha256, item.LastWriteUtc)).ToArray();
            // The output verifier already checks payloads for the common single-copy case.
            // With alternatives, validate the selected copy before committing to a full write.
            var location = locations.Length == 1 ? locations[0] :
                await ResolveAlternateAsync(store, locations, verifiedDirectories, ct, donorStamps);
            sources.Add(entry.TensorName, (location ?? throw new InvalidDataException(
                $"Recipe {recipe.Sha256} lacks a verified donor for tensor {entry.TensorName} (payload {entry.PayloadSha256}, backing pack {entry.BackingSourceSha256}).")).Path);
        }

        await RunWriterAsync(primary, recipe.DirectorySha256, sources, stage, workingDirectory, pack, measurement, ct,
            nativeMetadata: nativeMetadata);
        foreach (var (key, stamp) in donorStamps)
            if (stamp != null && await BenchmarkEvidenceService.ReadLinuxFileStampAsync(key.Path, ct) != stamp)
                throw new IOException("A verified GGUF donor changed during graph export.");
    }

    internal static async Task<TensorInventoryLocation?> ResolveAlternateAsync(TensorInventoryStore store,
        IEnumerable<TensorInventoryLocation> locations,
        HashSet<(string Path, string SourceSha256, DateTime LastWriteUtc)> verifiedDirectories,
        CancellationToken ct, Dictionary<(string Path, string SourceSha256), string?>? donorStamps = null)
    {
        foreach (var location in locations)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                if (donorStamps != null)
                {
                    var fileKey = (location.Path, location.SourceSha256);
                    if (!donorStamps.TryGetValue(fileKey, out var stamp))
                    {
                        stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct);
                        if (stamp != null && !await store.VerifyPackLocationAsync(location, stamp, ct))
                            stamp = null;
                        donorStamps.Add(fileKey, stamp);
                    }
                    if (stamp != null)
                        return location;
                }

                var key = (location.Path, location.SourceSha256, location.LastWriteUtc);
                if (!verifiedDirectories.Contains(key))
                {
                    var (extent, sha) = store.GetDirectoryIdentity(location.SourceSha256);
                    if (await TensorInventorySourceReader.HashPrefixAsync(location.Path, extent, ct) != sha)
                        continue;
                    verifiedDirectories.Add(key);
                }

                await location.CopyVerifiedAsync(Stream.Null, ct);
                return location;
            }
            catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException or
                FileNotFoundException or DirectoryNotFoundException)
            {
                // Another independently verified location may carry the exact payload.
            }
        }

        return null;
    }

    internal async Task RunWriterAsync(string primary, string directorySha256, IReadOnlyDictionary<string, string> sources,
        string stage, string workingDirectory, bool pack, string? measurement, CancellationToken ct,
        IReadOnlyDictionary<string, long>? indexedLengths = null, NativeTensorMetadata? nativeMetadata = null,
        IReadOnlyDictionary<string, string>? indexedShapes = null)
    {
        Directory.CreateDirectory(workingDirectory);
        string script = Path.Combine(workingDirectory, $"export-recipe-{Guid.NewGuid():N}.py");
        string request = Path.ChangeExtension(script, ".json");
        try
        {
            var assembly = Assembly.GetExecutingAssembly();
            using var resource = assembly.GetManifestResourceStream("MagicQuant.TensorGraph.export_recipe.py")
                ?? throw new InvalidOperationException("The tensor graph exporter resource is missing.");
            await using (var file = new FileStream(script, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                await resource.CopyToAsync(file, ct);
            await File.WriteAllTextAsync(request, JsonSerializer.Serialize(new
            {
                Primary = primary, DirectorySha256 = directorySha256, Output = stage, Sources = sources,
                Pack = pack, Measurement = measurement, IndexedLengths = indexedLengths,
                NativeMetadata = nativeMetadata, IndexedShapes = indexedShapes,
            }), ct);
            await python.RunPythonScriptAsync(script, [request], ct: ct);
        }
        finally
        {
            File.Delete(request);
            File.Delete(script);
        }
    }

    internal static string LocatePrimary(TensorInventoryStore store, TensorRecipe recipe) =>
        GetLocation(store.Locate(recipe.PrimarySourceSha256, recipe.Entries[0].TensorName), recipe.Entries[0].TensorName).Path;

    internal static void PopulateProtectedReadback(GgufTensorReadResult metadata, IndexedTensorSource artifact,
        IReadOnlyCollection<string> names)
    {
        var readback = artifact.Tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
        foreach (string name in names)
        {
            if (!metadata.ProtectedTensors.TryGetValue(name, out var directory) ||
                !readback.TryGetValue(name, out var tensor) ||
                directory.Scheme != tensor.Type || directory.Shape != tensor.Shape ||
                directory.ByteCount != tensor.Length || string.IsNullOrEmpty(tensor.Sha256))
                throw new InvalidDataException($"Protected tensor '{name}' is missing or inconsistent in the standalone readback.");
            metadata.ProtectedTensors[name] = directory with { Sha256 = tensor.Sha256 };
        }
    }

    internal static void VerifyPayloads(TensorRecipe recipe, IndexedTensorSource export)
    {
        var observed = export.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        if (observed.Count != recipe.Entries.Count)
            throw new InvalidDataException("Export changed the recipe tensor inventory.");
        foreach (var entry in recipe.Entries)
            if (!observed.TryGetValue(entry.TensorName, out var tensor) || tensor.Type != entry.Type ||
                tensor.Shape != entry.Shape || tensor.Length != entry.Length || tensor.Sha256 != entry.PayloadSha256)
                throw new InvalidDataException($"Export failed exact payload verification: {entry.TensorName}");
    }

    private static TensorInventoryLocation GetLocation(IEnumerable<TensorInventoryLocation> locations, string tensorName) =>
        locations.FirstOrDefault(IsLive)
        ?? throw new InvalidDataException($"No unmodified tensor backing file exists for {tensorName}.");

    private static bool IsLive(TensorInventoryLocation location)
    {
        var file = new FileInfo(location.Path);
        return file.Exists && file.Length == location.FileLength && file.LastWriteTimeUtc == location.LastWriteUtc;
    }
}
