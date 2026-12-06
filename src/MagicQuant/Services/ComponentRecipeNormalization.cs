using System.Text.Json;
using System.Text.Json.Serialization;

namespace MagicQuant.Services;

internal enum ComponentDonorEligibility
{
    ComponentOnly,
    ComponentAndDiscovery
}

internal sealed record ExternalComponentRecipe(
    string OriginalArtifactIdentity,
    IReadOnlyDictionary<string, string> OriginalTensorAssignments,
    ComponentDonorEligibility Eligibility,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    IReadOnlyList<ExternalRecipeShard>? OriginalShards = null);

internal sealed record ExternalRecipeShard(string Path, long Bytes, string Sha256);

internal sealed record NormalizedComponentRecipe(
    string OriginalArtifactIdentity,
    string Identity,
    IReadOnlyDictionary<string, string> EffectiveTensorAssignments);

internal static class ComponentRecipeNormalization
{
    internal static ExternalComponentRecipe ReadDiscoveryDonor(string json)
    {
        var donor = JsonSerializer.Deserialize<ExternalComponentRecipe>(json, RecipeJsonOptions)
            ?? throw new InvalidDataException("External rehearsal recipe is empty.");
        if (donor.Eligibility != ComponentDonorEligibility.ComponentAndDiscovery ||
            !HasValidOriginalIdentity(donor) ||
            donor.OriginalTensorAssignments is not { Count: > 0 } ||
            donor.OriginalTensorAssignments.Any(pair =>
                string.IsNullOrWhiteSpace(pair.Key) || string.IsNullOrWhiteSpace(pair.Value)))
            throw new InvalidDataException("External rehearsal needs a complete discovery donor map and a valid original artifact identity.");
        return donor;
    }

    private static readonly JsonSerializerOptions RecipeJsonOptions = new(JsonSerializerDefaults.Web)
    {
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        Converters = { new JsonStringEnumConverter<ComponentDonorEligibility>(allowIntegerValues: false) }
    };

    internal static bool HasValidOriginalIdentity(ExternalComponentRecipe donor)
    {
        if (!IsSha256(donor.OriginalArtifactIdentity))
            return false;
        if (donor.OriginalShards is not { } shards)
            return true;
        if (shards.Count < 2 || shards.Any(shard =>
                shard == null || string.IsNullOrWhiteSpace(shard.Path) || shard.Bytes <= 0 || !IsSha256(shard.Sha256)) ||
            shards.Select(shard => shard.Path).Distinct(StringComparer.Ordinal).Count() != shards.Count)
            return false;

        string identity = BenchmarkEvidenceService.HashJson(new
        {
            Schema = 1,
            Shards = shards.OrderBy(shard => shard.Path, StringComparer.Ordinal)
                .Select(shard => new { shard.Path, shard.Bytes, Sha256 = shard.Sha256.ToLowerInvariant() })
                .ToArray()
        });
        return string.Equals(identity, donor.OriginalArtifactIdentity, StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsSha256(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);

    public static IReadOnlyDictionary<string, string> ExtractComponent(
        ExternalComponentRecipe donor,
        IReadOnlyCollection<string> tensorNames)
    {
        if (tensorNames.Count == 0 || tensorNames.Distinct(StringComparer.Ordinal).Count() != tensorNames.Count)
            throw new InvalidDataException("Component must resolve to unique tensor names.");

        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string name in tensorNames)
        {
            if (!donor.OriginalTensorAssignments.TryGetValue(name, out string? scheme) || string.IsNullOrWhiteSpace(scheme))
                throw new InvalidDataException($"Donor does not provide component tensor '{name}'.");
            result.Add(name, scheme);
        }

        return result;
    }

    public static NormalizedComponentRecipe Normalize(
        ExternalComponentRecipe donor,
        GgufTensorReadResult source,
        QualifiedComponentPayload fixedComponent)
    {
        if (donor.Eligibility != ComponentDonorEligibility.ComponentAndDiscovery)
            throw new InvalidOperationException("Component-only donors cannot contribute a discovery recipe.");
        if (!HasValidOriginalIdentity(donor))
            throw new InvalidDataException("A valid donor artifact identity is required.");
        if (!source.TensorNames.ToHashSet(StringComparer.Ordinal).SetEquals(donor.OriginalTensorAssignments.Keys)
            || source.TensorNames.Count != donor.OriginalTensorAssignments.Count)
            throw new InvalidDataException("Donor recipe does not exactly cover the resolved source inventory.");

        _ = ExtractComponent(donor, fixedComponent.Tensors.Keys.ToArray());
        var effective = new Dictionary<string, string>(donor.OriginalTensorAssignments, StringComparer.Ordinal);
        foreach (var (name, tensor) in source.ProtectedTensors)
            effective[name] = tensor.Scheme;
        foreach (var (name, tensor) in fixedComponent.Tensors)
        {
            if (source.ProtectedTensors.ContainsKey(name))
                throw new InvalidDataException($"Qualified tensor '{name}' conflicts with source-immutable ownership.");
            effective[name] = tensor.Scheme;
        }

        return new(donor.OriginalArtifactIdentity,
            ComputeIdentity(donor.OriginalArtifactIdentity, ComponentQualificationManifest.PayloadIdentity(fixedComponent), effective),
            effective);
    }

    internal static string ComputeIdentity(string originalArtifactIdentity, string componentPayloadIdentity,
        IReadOnlyDictionary<string, string> effective) => BenchmarkEvidenceService.HashJson(new
    {
        OriginalArtifactIdentity = originalArtifactIdentity,
        ComponentPayload = componentPayloadIdentity,
        EffectiveAssignments = effective.OrderBy(entry => entry.Key, StringComparer.Ordinal).ToArray()
    });
}
