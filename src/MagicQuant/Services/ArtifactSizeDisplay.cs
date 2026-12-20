using System.Globalization;

namespace MagicQuant.Services;

internal static class ArtifactSizeDisplay
{
    internal static bool IsEngramComponent(IEnumerable<string> names)
    {
        var tensors = names.ToArray();
        return tensors.Length > 0 && tensors.All(name =>
            name.Contains("engram", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("ngram", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("n_gram", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("per_layer_token_embd.", StringComparison.OrdinalIgnoreCase));
    }

    internal static string ToGB(ulong bytes) =>
        (bytes / 1000d / 1000d / 1000d).ToString("0.00", CultureInfo.InvariantCulture);

    internal static string ExcludingComponent(ulong total, ulong? component) =>
        component is ulong bytes && bytes < total ? ToGB(total - bytes) : "n/a";
}
