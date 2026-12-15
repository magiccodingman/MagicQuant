namespace MagicQuant.Services;

/// <summary>Separates the requested quantizer family from its effective mixed tensor recipe.</summary>
internal sealed record CalibrationNormalizedRecipe(string RequestedPolicy, string DisplayName, string EffectiveTypeMapSha256,
    IReadOnlyDictionary<string, string> AuthoritativeTypes)
{
    public string? MeasurementIdentity { get; init; }

    internal const string FileName = "calibration-normalized-recipe.json";

    internal static CalibrationNormalizedRecipe Create(string policy, IReadOnlyDictionary<string, string> preserved,
        IReadOnlyDictionary<string, string> effectiveTypes)
    {
        string digest = BenchmarkEvidenceService.HashJson(
            effectiveTypes.OrderBy(item => item.Key, StringComparer.Ordinal).ToArray());
        return new(policy, $"{policy}-calibration-normalized-{digest[..12]}", digest, preserved);
    }
}
