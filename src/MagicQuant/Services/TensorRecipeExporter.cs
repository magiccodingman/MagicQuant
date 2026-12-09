using System.Reflection;
using System.Text.Json;
using MagicQuant.Helpers;

namespace MagicQuant.Services;

internal sealed class TensorRecipeExporter(PythonManager python, TensorInventoryStore store)
{
    public Task<IndexedTensorSource> ExportAsync(string recipeSha256, string outputPath, string workingDirectory,
        CancellationToken ct) =>
        WriteAsync(ResolveRecipe(recipeSha256), outputPath, workingDirectory, pack: false, ct);

    public async Task<IndexedTensorSource> RetainPackAsync(string recipeSha256, IReadOnlySet<string> tensorNames,
        string packDirectory, string workingDirectory, CancellationToken ct)
    {
        var recipe = ResolveRecipe(recipeSha256);
        var entries = recipe.Entries.Where(entry => tensorNames.Contains(entry.TensorName)).ToArray();
        if (entries.Length == 0 || entries.Length != tensorNames.Count || entries.Length >= recipe.Entries.Count)
            throw new InvalidDataException("A pack requires a nonempty proper subset of recipe tensor names.");
        var pack = recipe with { Entries = entries };
        byte[] identity = JsonSerializer.SerializeToUtf8Bytes(new
        {
            Version = 1, recipe.DirectorySha256,
            Entries = entries.Select(entry => new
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
                written = await WriteAsync(pack, output, workingDirectory, pack: true, ct);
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

    private async Task<IndexedTensorSource> WriteAsync(TensorRecipe recipe, string outputPath, string workingDirectory,
        bool pack, CancellationToken ct)
    {
        outputPath = Path.GetFullPath(outputPath);
        if (File.Exists(outputPath))
            throw new IOException($"Output GGUF already exists: {outputPath}");

        var primary = GetLocation(store.Locate(recipe.PrimarySourceSha256, recipe.Entries[0].TensorName),
            recipe.Entries[0].TensorName).Path;
        var sources = recipe.Entries.ToDictionary(entry => entry.TensorName,
            entry => GetLocation(store.LocatePayload(entry), entry.TensorName).Path, StringComparer.Ordinal);

        Directory.CreateDirectory(workingDirectory);
        string outputDirectory = Path.GetDirectoryName(outputPath)!;
        if (!Directory.Exists(outputDirectory))
            throw new DirectoryNotFoundException($"Export output directory does not exist: {outputDirectory}");
        string stage = Path.Combine(outputDirectory, $".{Guid.NewGuid():N}.partial.gguf");
        string script = Path.Combine(workingDirectory, $"export-recipe-{Guid.NewGuid():N}.py");
        string request = Path.ChangeExtension(script, ".json");
        try
        {
            var assembly = Assembly.GetExecutingAssembly();
            using var resource = assembly.GetManifestResourceStream("MagicQuant.TensorGraph.export_recipe.py")
                ?? throw new InvalidOperationException("The tensor graph exporter resource is missing.");
            await using (var file = new FileStream(script, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                await resource.CopyToAsync(file, ct);
            await File.WriteAllTextAsync(request, JsonSerializer.Serialize(new { Primary = primary, recipe.DirectorySha256, Output = stage, Sources = sources, Pack = pack }), ct);
            await python.RunPythonScriptAsync(script, [request], ct: ct);
            var metadata = await new GgufMetadataReader(python).ReadAsync(stage, workingDirectory, ct,
                fingerprintProtectedPayloads: false);
            var verified = await TensorInventorySourceReader.ReadAsync(stage, metadata, ct);
            VerifyPayloads(recipe, verified);
            ct.ThrowIfCancellationRequested();
            File.Move(stage, outputPath, overwrite: false);
            return verified with { Path = outputPath };
        }
        finally
        {
            File.Delete(stage);
            File.Delete(request);
            File.Delete(script);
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
        locations.FirstOrDefault(location =>
        {
            var file = new FileInfo(location.Path);
            return file.Exists && file.Length == location.FileLength && file.LastWriteTimeUtc == location.LastWriteUtc;
        }) ?? throw new InvalidDataException($"No unmodified tensor backing file exists for {tensorName}.");
}
