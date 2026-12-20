using System.Text.Json;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;

namespace MagicQuant.Helpers;

// Process-local like RuntimeSearchSpace. Never persisted as a GGML type.
internal static class OriginalGroups
{
    private static readonly Dictionary<byte, string[]> Members = new();
    private static readonly HashSet<byte> MatchesBlanket = new();
    private static IReadOnlyDictionary<string, string> Types = new Dictionary<string, string>();
    private static HashSet<string> Frozen = new(StringComparer.Ordinal);
    internal static object Identity => new { Groups = Members.Keys.Order().ToArray(), Same = MatchesBlanket.Order().ToArray() };
    internal static bool Enabled(TensorGroup group) => Members.ContainsKey(group.UniqueId);
    internal static void Reset()
    {
        Members.Clear();
        MatchesBlanket.Clear();
        Types = new Dictionary<string, string>();
        Frozen = new(StringComparer.Ordinal);
    }

    internal static void Configure(IReadOnlyDictionary<string, string> types, IEnumerable<string> frozen,
        IEnumerable<TensorGroup> active, bool enabled)
    {
        Reset();
        if (!enabled) return;
        Types = types;
        Frozen = frozen.ToHashSet(StringComparer.Ordinal);
        foreach (var group in active)
        {
            var names = types.Keys.Where(n => !InactiveMtp.Contains(n) && TReg.FindMatchingGroups(n).Contains(group)).ToArray();
            if (names.Length == 0) continue;
            Members[group.UniqueId] = names;
            if (names.All(n => Frozen.Contains(n) || types[n] == TensorWeightScheme.GetCurrentNativePrecisionScheme().Names[0]))
                MatchesBlanket.Add(group.UniqueId);
        }
    }

    internal static bool SameAsOriginal(TensorGroup group, byte id) =>
        Enabled(group) && (id == BaselineQuants.OriginalGroupId ||
            id == BaselineQuants.GetExactOverrideStorageId(TensorWeightScheme.GetCurrentNativePrecisionScheme()) &&
                MatchesBlanket.Contains(group.UniqueId) ||
            BaselineQuants.IsNativeExactAlias(id) && id != BaselineQuants.GetExactOverrideStorageId(TensorWeightScheme.GetCurrentNativePrecisionScheme()) && Members[group.UniqueId].All(n =>
                Frozen.Contains(n) || Types[n] == BaselineQuants.ResolveExactOverrideScheme(id).Names[0]));

    internal static bool IsAnchor(TensorGroup group, byte id) =>
        BaselineQuants.IsNativeExactAlias(id) && (!Enabled(group) ||
            id == BaselineQuants.GetExactOverrideStorageId(TensorWeightScheme.GetCurrentNativePrecisionScheme()) ||
            MatchesBlanket.Contains(group.UniqueId) && SameAsOriginal(group, id));

    internal static string[] Names(HybridQuant quant) => quant.Tensors
        .Where(t => t.ExactTensorScheme == TensorWeightScheme.Original)
        .SelectMany(t => Members.TryGetValue(t.TGroup.UniqueId, out var names) ? names :
            throw new InvalidDataException($"Original group '{t.TGroup.Name}' lacks an authoritative source map."))
        .Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();

    internal static string[] ProtectedNames(HybridQuant quant) =>
        Config.FreezeTensorNames.Concat(InactiveMtp.Names).Concat(Names(quant)).Distinct(StringComparer.Ordinal).ToArray();

    internal static void BindAnchor(HybridQuant blanket, TensorInventoryStore? inventory, IndexedTensorSource? source)
    {
        if (inventory == null || source == null || Members.Count == 0) return;
        string path = Path.Combine(new ModelArtifactPathService().GetBenchmarkDir(QuantizationService.GetHybridName(blanket)), "bench_metrics.json");
        if (!File.Exists(path)) return;
        var evidence = JsonSerializer.Deserialize<BenchmarkResult>(File.ReadAllText(path))?.Evidence;
        if (evidence?.NativeSourceSha256 != source.Sha256 || evidence.SelectedGraph is not { } graph ||
            inventory.ReadRecipe(graph.RecipeSha256) is not { } recipe || recipe.PrimarySourceSha256 != source.Sha256) return;
        var entries = recipe.Entries.ToDictionary(x => x.TensorName);
        var native = source.Tensors.ToDictionary(x => x.Name);
        foreach (var (id, names) in Members)
        {
            if (names.SelectMany(WithCompanions).Distinct().All(n => entries.TryGetValue(n, out var t) &&
                native.TryGetValue(n, out var original) && t.PayloadSha256 == original.Sha256 &&
                t.Type == original.Type && t.Shape == original.Shape && t.Length == original.Length))
                MatchesBlanket.Add(id);
            else MatchesBlanket.Remove(id);
        }
    }

    private static IEnumerable<string> WithCompanions(string name)
    {
        yield return name;
        string prefix = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^7] : name;
        foreach (string suffix in new[] { ".scale", ".input_scale" })
            if (Types.ContainsKey(prefix + suffix)) yield return prefix + suffix;
    }

    internal static IEnumerable<BaselineQuants> DistinctExactChoices(TensorGroup group)
    {
        if (!Enabled(group)) yield break;
        if (!MatchesBlanket.Contains(group.UniqueId)) yield return BaselineQuants.OriginalGroup;
        if (RuntimeSearchSpace.IsBf16TensorChoiceSuppressed(group)) yield break;
        foreach (var alias in BaselineQuants.GetExactHighPrecisionAliases(RuntimeSearchSpace.AllowHighPrecisionHybrids))
            if (!IsAnchor(group, alias.UniqueId) && !SameAsOriginal(group, alias.UniqueId)) yield return alias;
    }

    internal static HybridQuant Isolation(IEnumerable<TensorGroup> groups, TensorGroup group, BaselineQuants choice)
    {
        var quant = HybridQuant.CreateExactBlanket(BaselineQuants.DiscoveryAnchor, groups, TensorWeightScheme.GetCurrentNativePrecisionScheme());
        quant.SetExactOverride(group, BaselineQuants.ResolveExactOverrideScheme(choice.UniqueId));
        return quant;
    }
}
