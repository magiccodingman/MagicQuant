using System.Collections.Concurrent;

namespace MagicQuant.Services;

// Secondary indexes over observations already authenticated by ReadCurrentAsync.
// Never a source of benchmark eligibility. Conflicting records force normal resolution.
internal static class HistoricalGraphPlans
{
    private static readonly ConcurrentDictionary<QualifiedGraphConstruction, (string Recipe, string Header)> Recipes = new();
    private static readonly ConcurrentDictionary<(string Recipe, string Directory, string Header), TensorRecipeLayout> Layouts = new();
    private static readonly TensorRecipeLayout Conflict = new(0, 0);

    internal static void Remember(ProductionGraphConstruction production, TensorRecipe recipe, TensorRecipeLayout layout)
    {
        if (production.NativeSourceSha256 != recipe.PrimarySourceSha256 ||
            production.Invocation is not { Arguments: not null, Toolchain.Length: > 0 }) return;
        var key = production.Invocation.BindSource(recipe.PrimarySourceSha256);
        var binding = (recipe.Sha256, production.NativeMetadataSha256);
        Recipes.AddOrUpdate(key, binding, (_, old) => old == binding ? old : ("", ""));

        int alignment = layout.Alignment;
        if (alignment <= 0 || (alignment & (alignment - 1)) != 0 ||
            layout.ProjectedMetadataSha256 != production.NativeMetadataSha256 ||
            layout.AlignedHeaderBytes <= 0 || layout.AlignedHeaderBytes % alignment != 0 ||
            layout.TensorPayloadBytes != recipe.Entries.Sum(e => e.Length) ||
            layout.SerializedBytes - layout.AlignedHeaderBytes != recipe.Entries.Sum(e =>
                checked((e.Length + alignment - 1) / alignment * alignment))) return;
        Layouts.AddOrUpdate((recipe.Sha256, recipe.DirectorySha256, production.NativeMetadataSha256),
            layout, (_, old) => old == layout ? old : Conflict);
    }

    internal static string? Recipe(QualifiedGraphConstruction key) =>
        Recipes.TryGetValue(key, out var hit) && hit.Recipe.Length > 0 ? hit.Recipe : null;

    internal static async Task<NativeTensorMetadata?> HeaderAsync(QualifiedGraphConstruction key, string? root,
        CancellationToken ct)
    {
        if (root == null || !Recipes.TryGetValue(key, out var hit) || hit.Header.Length != 64 ||
            !hit.Header.All(Uri.IsHexDigit)) return null;
        string path = Path.Combine(root, "DerivedEvidence", "headers", hit.Header + ".gguf");
        return File.Exists(path) && await BenchmarkEvidenceService.HashGraphInputAsync(path, ct) == hit.Header
            ? new NativeTensorMetadata(path, hit.Header) : null;
    }

    internal static TensorRecipeLayout? Layout(TensorRecipe recipe, string header) =>
        Layouts.TryGetValue((recipe.Sha256, recipe.DirectorySha256, header), out var value) && value != Conflict
            ? value : null;
}
