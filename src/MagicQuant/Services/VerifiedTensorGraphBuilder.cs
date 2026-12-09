using MagicQuant.Helpers;

namespace MagicQuant.Services;

internal sealed class VerifiedTensorGraphBuilder(PythonManager python, TensorInventoryStore store, IndexedTensorSource source)
{
    public async Task<(TensorRecipe Recipe, IndexedTensorSource Artifact)?> TryBuildAsync(string architecture,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames, int threads,
        string output, string workingDirectory, CancellationToken ct, bool scratchWriterHeld = false)
    {
        var recipe = await TryResolveAsync(architecture, plannedTypes, protectedNames, threads, ct);
        if (recipe == null)
            return null;
        var artifact = await new TensorRecipeExporter(python, store)
            .ExportAsync(recipe.Sha256, output, workingDirectory, ct, scratchWriterHeld);
        return (recipe, artifact);
    }

    public async Task<(SelectedTensorGraphLoad Load, TensorRecipeLayout Layout)> PrepareSelectedAsync(
        TensorRecipe recipe, string workingDirectory, CancellationToken ct)
    {
        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, ct);
        var layout = await new TensorRecipeExporter(python, store).MeasureLayoutAsync(recipe.Sha256, workingDirectory, ct);
        return (load, layout);
    }

    public async Task<TensorRecipe?> TryResolveAsync(string architecture,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames, int threads,
        CancellationToken ct)
    {
        var changed = EligibleChanges(architecture, source.Tensors, plannedTypes, protectedNames);
        if (changed == null)
            return null;

        string revision = $"sha256:{source.Sha256}";
        string toolchain = await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct);
        var overrides = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var tensor in changed)
        {
            var request = NativeTensorPackEncoder.CreateRequest(source, revision, tensor, plannedTypes[tensor.Name],
                toolchain, matrixSha256: null, threads);
            var encoding = store.FindEncoding(request).FirstOrDefault(candidate => File.Exists(candidate.Path));
            if (encoding == null)
                return null;
            overrides.Add(tensor.Name, encoding.SourceSha256);
        }

        return store.ComposeRecipe(source.Sha256, overrides, protectedNames);
    }

    internal static IReadOnlyList<IndexedTensor>? EligibleChanges(string architecture, IReadOnlyList<IndexedTensor> tensors,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames)
    {
        if (architecture != "lfm3" || tensors.Count != plannedTypes.Count)
            return null;
        var changed = new List<IndexedTensor>();
        foreach (var tensor in tensors)
        {
            if (!plannedTypes.TryGetValue(tensor.Name, out string? type))
                return null;
            if (type == tensor.Type)
                continue;
            // Scope the first production route to the byte-qualified, uncalibrated witness.
            if (tensor.Name != "blk.0.ffn_down.weight" || tensor.Type != "BF16" ||
                tensor.Shape != "7680,2048" || type != "Q8_0" || protectedNames.Contains(tensor.Name))
                return null;
            changed.Add(tensor);
        }
        return changed.Count == 1 ? changed : null;
    }
}
