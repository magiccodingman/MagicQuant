using MagicQuant.Runtime;

namespace MagicQuant.Services;

/// <summary>
/// A bounded composition class built from independently measured recipes with the same
/// authoritative primary and execution route. Admission concerns the selected loader;
/// the caller must separately prove the candidate's native construction contract.
/// </summary>
internal sealed class SelectedGraphExecutionClass
{
    private readonly HashSet<Extent> _witnessedExtents;
    private readonly TensorGraphEvaluationContract _route;

    private SelectedGraphExecutionClass(string primarySha256, string directorySha256,
        TensorGraphEvaluationContract route, HashSet<Extent> witnessedExtents, int tensorCount)
    {
        PrimarySha256 = primarySha256;
        DirectorySha256 = directorySha256;
        _route = route;
        _witnessedExtents = witnessedExtents;
        TensorCount = tensorCount;
    }

    private string PrimarySha256 { get; }
    private string DirectorySha256 { get; }
    private int TensorCount { get; }

    internal static SelectedGraphExecutionClass Qualify(TensorInventoryStore store,
        IReadOnlyList<SelectedGraphQualification> witnesses)
    {
        if (witnesses.Select(witness => witness.Selected.RecipeSha256).Distinct(StringComparer.Ordinal).Count() < 2)
            throw new InvalidDataException("A selected execution class requires distinct paired recipes.");

        var route = witnesses[0].Selected;
        var ordinaryRoute = witnesses[0].Ordinary;
        TensorRecipe? primary = null;
        var extents = new HashSet<Extent>();
        foreach (var witness in witnesses)
        {
            witness.Verify(store, witness.Selected);
            var recipe = store.ReadRecipe(witness.Selected.RecipeSha256)
                ?? throw new InvalidDataException("An execution class witness has no retained recipe.");
            primary ??= recipe;
            if (recipe.PrimarySourceSha256 != primary.PrimarySourceSha256 ||
                recipe.DirectorySha256 != primary.DirectorySha256 || recipe.Entries.Count != primary.Entries.Count ||
                witness.Construction?.NativeSourceSha256 != primary.PrimarySourceSha256 ||
                witness.Selected with { RecipeSha256 = route.RecipeSha256 } != route ||
                witness.Ordinary with { RecipeSha256 = ordinaryRoute.RecipeSha256 } != ordinaryRoute)
                throw new InvalidDataException("Execution class witnesses differ in primary, native source or evaluation route.");

            extents.UnionWith(recipe.Entries.Select(Extent.FromEntry));
        }

        return new(primary!.PrimarySourceSha256, primary.DirectorySha256, route, extents, primary.Entries.Count);
    }

    internal bool Admits(TensorRecipe recipe, TensorGraphEvaluationContract evaluation) =>
        recipe.Sha256 == evaluation.RecipeSha256 &&
        evaluation with { RecipeSha256 = _route.RecipeSha256 } == _route &&
        CoversRecipe(recipe);

    internal bool CoversRecipe(TensorRecipe recipe) =>
        recipe.PrimarySourceSha256 == PrimarySha256 && recipe.DirectorySha256 == DirectorySha256 &&
        recipe.Entries.Count == TensorCount && recipe.Entries.All(entry => _witnessedExtents.Contains(Extent.FromEntry(entry)));

    // Resolve the native payload contract before encoding. A type match alone
    // cannot authorize a change when the witnesses disagree on the bytes.
    internal IReadOnlyDictionary<string, string>? ResolveExpectedPayloads(IndexedTensorSource source,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames)
    {
        using var trace = PipelineTrace.Begin("graph.class-extent-coverage");
        if (source.Sha256 != PrimarySha256 || source.DirectorySha256 != DirectorySha256 ||
            source.Tensors.Count != TensorCount || plannedTypes.Count != TensorCount)
        {
            trace?.SetOutcome(new { reason = "authority-or-inventory-mismatch" });
            return null;
        }

        var expected = new Dictionary<string, string>(StringComparer.Ordinal);
        var witnessed = _witnessedExtents.ToLookup(extent => (extent.Name, extent.Type, extent.Shape));
        foreach (var tensor in source.Tensors)
        {
            if (!plannedTypes.TryGetValue(tensor.Name, out string? type))
                return null;
            if (type == tensor.Type)
            {
                if (!_witnessedExtents.Contains(new(tensor.Name, type, tensor.Shape, tensor.Length, tensor.Sha256)) &&
                    (protectedNames.Contains(tensor.Name) || NativeSingletonEntry(tensor, source.Sha256) == null))
                {
                    trace?.SetOutcome(new { reason = "unwitnessed-authoritative-extent", tensor = tensor.Name, type });
                    return null;
                }
                continue;
            }
            if (protectedNames.Contains(tensor.Name))
                return null;

            var possible = witnessed[(tensor.Name, type, tensor.Shape)];
            if (possible.Take(2).Count() != 1)
            {
                trace?.SetOutcome(new { reason = "missing-or-ambiguous-encoded-extent", tensor = tensor.Name, type });
                return null;
            }
            expected.Add(tensor.Name, possible.Single().PayloadSha256);
        }
        return expected;
    }

    internal TensorRecipeEntry? NativeSingletonEntry(IndexedTensor tensor, string sourceSha256)
    {
        var primary = new TensorRecipeEntry(tensor.Name, sourceSha256, tensor.Type, tensor.Shape, tensor.Length, tensor.Sha256);
        var projected = primary with { Shape = "2048" };
        if (!TensorInventoryStore.IsQwen4NativeSingleton(primary, projected) ||
            !_witnessedExtents.Contains(Extent.FromEntry(projected)) || _witnessedExtents.Contains(Extent.FromEntry(primary)))
            return null;
        return projected;
    }

    internal TensorGraphEvaluationContract? BindLiveRoute(TensorRecipe recipe, TensorGraphEvaluationContract proposed)
    {
        var evaluation = proposed with { ExecutionPlacement = _route.ExecutionPlacement };
        return Admits(recipe, evaluation) ? evaluation : null;
    }

    private sealed record Extent(string Name, string Type, string Shape, long Bytes, string PayloadSha256)
    {
        internal static Extent FromEntry(TensorRecipeEntry entry) =>
            new(entry.TensorName, entry.Type, entry.Shape, entry.Length, entry.PayloadSha256);
    }
}
