using System.Text.Json;

namespace MagicQuant.Services;

// Explicit detached input, opened only after the independent proposal file is durable.
internal static class CarrierReceipts
{
    internal sealed record Transfer(string Directory, TensorGraphEvaluationContract Contract,
        TensorGraphObservation Observation, TensorRecipe Map, string Parent, string Label, int[]? Donors = null);
    private static readonly AsyncLocal<Dictionary<string, Transfer>?> Current = new();
    internal static void Clear() => Current.Value = null;
    internal static void Bind(IEnumerable<Transfer> transfers) =>
        Current.Value = transfers.ToDictionary(x => x.Map.Sha256);

    internal static bool TryGet(TensorGraphEvaluationContract contract, out Transfer imported)
    {
        imported = null!;
        if (Current.Value?.GetValueOrDefault(contract.RecipeSha256) is not { } match) return false;
        if (match.Contract != contract)
            throw new InvalidDataException($"Held-out route changed for {match.Label}. No replacement score authorized.");
        imported = match;
        return true;
    }

    internal static async Task<List<Transfer>> Read(string? path, string source, CancellationToken ct)
    {
        List<Transfer> result = [];
        if (path == null) return result;
        string root = Path.GetDirectoryName(Path.GetFullPath(path))!;
        using var index = JsonDocument.Parse(await File.ReadAllBytesAsync(path, ct));
        using var lineage = JsonDocument.Parse(await File.ReadAllBytesAsync(Path.Combine(root, "extended.json"), ct));
        foreach (var item in index.RootElement.EnumerateArray())
        {
            string label = item.GetProperty("path").GetString()!;
            if (!System.Text.RegularExpressions.Regex.IsMatch(label, @"\Adata/[0-9]+\z")) throw new InvalidDataException("Invalid receipt path.");
            string folder = Path.Combine(root, label);
            using var plan = JsonDocument.Parse(await File.ReadAllBytesAsync(Path.Combine(folder, "plan.json"), ct));
            var doc = plan.RootElement;
            var contract = doc.GetProperty("contract").Deserialize<TensorGraphEvaluationContract>()!;
            var map = doc.GetProperty("map").Deserialize<TensorRecipe>()!;
            var obs = JsonSerializer.Deserialize<TensorGraphObservation>(item.GetProperty("rawObservation").GetString()!)!;
            var identity = contract.Identify();
            if (map.PrimarySourceSha256 != source || contract.RecipeSha256 != map.Sha256 ||
                map.Sha256 != TensorInventoryStore.IdentifyRecipe(map.DirectorySha256, map.Entries) ||
                item.GetProperty("recipe").GetString() != map.Sha256 || identity.Sha256 != item.GetProperty("evaluation").GetString() ||
                identity.Json != item.GetProperty("rawContract").GetString() || obs.IntentionalRepeat ||
                obs.ActualOffloadLayers != contract.ActualOffloadLayers || contract.Route != TensorGraphEvaluationRoute.FreshSelected)
                throw new InvalidDataException($"Unmatched graph contract {label}.");
            string prefix = Path.Combine(folder, obs.ObservationId.ToString("N"));
            var trace = GraphPositionTrace.Read(await File.ReadAllBytesAsync(prefix + ".positions.0", ct));
            if (trace != obs.Trace || trace.CoordinatesSha256 != contract.CoordinatesSha256 ||
                await BenchmarkEvidenceService.HashFileAsync(prefix + ".log", ct) != obs.LogSha256 ||
                SelectedTensorGraphBenchmark.ReadOrdinaryPrecisionMetrics(prefix + ".log", trace).Ppl != obs.Perplexity)
                throw new InvalidDataException($"Unmatched position or log evidence {label}.");
            var record = lineage.RootElement[doc.GetProperty("id").GetInt32() - 1];
            result.Add(new(folder, contract, obs, map, record.GetProperty("recipe").GetString()!, label,
                record.GetProperty("donors").EnumerateObject().Select(d => d.Value.GetInt32()).Distinct().ToArray()));
        }
        return result;
    }
}
