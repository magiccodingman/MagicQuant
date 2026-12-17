using System.Text.Json;

namespace MagicQuant.Services;

internal static class HistoricalProviderDecision
{
    private sealed record Normalization(Dictionary<string, string> ProviderTensorTypes,
        Dictionary<string, string> NormalizedTensorTypes,
        QuantizationService.SourceRelativeExternalRecipePlans SourceRelativePlans);

    internal static bool? Resolve(string json, IReadOnlyDictionary<string, string> pinned,
        QuantizationService.SourceRelativeExternalRecipePlans live, bool competitive,
        IReadOnlyDictionary<string, string>? learned)
    {
        Normalization? prior;
        try { prior = JsonSerializer.Deserialize<Normalization>(json); }
        catch (JsonException) { return null; }
        if (prior?.SourceRelativePlans is not { } historical ||
            prior.ProviderTensorTypes == null || prior.NormalizedTensorTypes == null ||
            pinned.Count == 0 || prior.ProviderTensorTypes.Count != pinned.Count ||
            pinned.Any(x => prior.ProviderTensorTypes.GetValueOrDefault(x.Key) != x.Value) ||
            historical.PreservedConstructionIdentity != live.PreservedConstructionIdentity ||
            historical.CompetitiveConstructionIdentity != live.CompetitiveConstructionIdentity ||
            historical.Preserved == null || historical.Competitive == null ||
            !historical.Preserved.SequenceEqual(live.Preserved) ||
            !historical.Competitive.SequenceEqual(live.Competitive)) return null;

        var map = competitive ? live.Competitive : live.Preserved;
        bool duplicate = competitive && live.IdenticalEffectiveMap;
        if (map.Count == 0 || map.Count != prior.NormalizedTensorTypes.Count ||
            (!duplicate && learned?.Count != map.Count)) return null;
        foreach (var tensor in map)
            if (prior.NormalizedTensorTypes.GetValueOrDefault(tensor.Name) != tensor.Effective.Format ||
                (!duplicate && learned!.GetValueOrDefault(tensor.Name) != tensor.Effective.Format))
                return null;
        return duplicate;
    }
}
