using System.Reflection;
using System.Text.Json;
using MagicQuant.Helpers;

namespace MagicQuant.Services;

internal sealed class TensorRecipeExporter(PythonManager python, TensorInventoryStore store)
{
    public async Task<IndexedTensorSource> ExportAsync(string recipeSha256, string outputPath, string workingDirectory,
        CancellationToken ct)
    {
        var recipe = store.ReadRecipe(recipeSha256)
            ?? throw new InvalidDataException("Unknown inventory recipe.");
        outputPath = Path.GetFullPath(outputPath);
        if (File.Exists(outputPath))
            throw new IOException($"Output GGUF already exists: {outputPath}");

        var primary = GetLocation(recipe.PrimarySourceSha256, recipe.Entries[0].TensorName).Path;
        var sources = recipe.Entries.ToDictionary(entry => entry.TensorName, entry =>
        {
            var location = GetLocation(entry.BackingSourceSha256, entry.TensorName);
            if (location.Tensor.Sha256 != entry.PayloadSha256 || location.Tensor.Type != entry.Type ||
                location.Tensor.Shape != entry.Shape || location.Tensor.Length != entry.Length)
                throw new InvalidDataException($"Indexed backing conflicts with recipe: {entry.TensorName}");
            return location.Path;
        }, StringComparer.Ordinal);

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
            await File.WriteAllTextAsync(request, JsonSerializer.Serialize(new { Primary = primary, recipe.DirectorySha256, Output = stage, Sources = sources }), ct);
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

    private TensorInventoryLocation GetLocation(string sourceSha, string tensorName) =>
        store.Locate(sourceSha, tensorName).FirstOrDefault(location =>
        {
            var file = new FileInfo(location.Path);
            return file.Exists && file.Length == location.FileLength && file.LastWriteTimeUtc == location.LastWriteUtc;
        }) ?? throw new InvalidDataException($"No unmodified tensor backing file exists for {tensorName}.");
}
