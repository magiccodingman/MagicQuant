namespace MagicQuant.Services;

internal enum ComponentDonorEligibility
{
    ComponentOnly,
    ComponentAndDiscovery
}

internal sealed record ExternalComponentRecipe(
    string OriginalArtifactIdentity,
    IReadOnlyDictionary<string, string> OriginalTensorAssignments,
    ComponentDonorEligibility Eligibility);

internal sealed record NormalizedComponentRecipe(
    string OriginalArtifactIdentity,
    string Identity,
    IReadOnlyDictionary<string, string> EffectiveTensorAssignments);

internal static class ComponentRecipeNormalization
{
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
        if (string.IsNullOrWhiteSpace(donor.OriginalArtifactIdentity))
            throw new InvalidDataException("Donor artifact identity is required.");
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

        string identity = BenchmarkEvidenceService.HashJson(new
        {
            donor.OriginalArtifactIdentity,
            ComponentPayload = ComponentQualificationManifest.PayloadIdentity(fixedComponent),
            EffectiveAssignments = effective.OrderBy(entry => entry.Key, StringComparer.Ordinal).ToArray()
        });
        return new(donor.OriginalArtifactIdentity, identity, effective);
    }
}
