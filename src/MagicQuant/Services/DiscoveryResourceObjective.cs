namespace MagicQuant.Services;

internal enum DiscoveryResourceAxis
{
    SerializedBytes,
    SerializedBytesExcludingFixedComponent
}

/// <summary>Defines the resource axis for derived decisions. Physical measurements retain their original size and identity.</summary>
internal sealed class DiscoveryResourceObjective
{
    private readonly QualifiedComponentPayload? _component;
    private readonly long _excludedBytes;

    public DiscoveryResourceAxis Axis { get; }
    public string Identity { get; }
    internal IReadOnlyCollection<string> ExcludedTensorNames => _component?.Tensors.Keys.ToArray() ?? [];

    public DiscoveryResourceObjective(DiscoveryResourceAxis axis, ComponentQualificationManifest? qualification = null)
    {
        Axis = axis;
        switch (axis)
        {
            case DiscoveryResourceAxis.SerializedBytes when qualification == null:
                Identity = BenchmarkEvidenceService.HashJson(new { Schema = 1, Axis = axis.ToString() });
                break;
            case DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent when qualification != null:
                _ = qualification.Write();
                _component = qualification.SelectedPayload
                    ?? throw new InvalidDataException("The selected optimization axis requires a confirmed component.");
                _excludedBytes = _component.Tensors.Values.Sum(tensor => tensor.ByteCount);
                Identity = BenchmarkEvidenceService.HashJson(new
                {
                    Schema = 1,
                    Axis = axis.ToString(),
                    Component = ComponentQualificationManifest.PayloadIdentity(_component)
                });
                break;
            default:
                throw new ArgumentException("The optimization axis and fixed component policy do not match.", nameof(axis));
        }
    }

    internal void ValidateAuthoritativeSource(string sourceSha256)
    {
        if (_component != null && !string.Equals(
                _component.AuthoritativeSourceSha256, sourceSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The resource objective belongs to another authoritative checkpoint.");
    }

    public ModelResourceFootprint Measure(long serializedBytes, GgufTensorReadResult metadata)
    {
        if (_component != null && !System.Text.Json.JsonElement.DeepEquals(_component.TensorOptions, metadata.ProtectedOptions))
            throw new InvalidDataException("The measured component options differ from the qualification receipt.");
        return ModelResourceFootprint.Measure(serializedBytes, metadata, _component?.Tensors ?? EmptyComponent);
    }

    public long ProjectNormalizedEstimate(long normalizedSerializedBytes)
    {
        if (normalizedSerializedBytes <= _excludedBytes)
            throw new ArgumentOutOfRangeException(nameof(normalizedSerializedBytes), "Size estimate must exceed the excluded bytes.");
        return normalizedSerializedBytes - _excludedBytes;
    }

    internal long ResolveSerializedCeiling(long maximumArtifactBytes, long? maximumOptimizationBytes)
        => ResolveSerializedCeiling(maximumArtifactBytes, maximumOptimizationBytes, _excludedBytes);

    internal static long ResolveSerializedCeiling(long maximumArtifactBytes, long? maximumOptimizationBytes, long excludedBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(excludedBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maximumArtifactBytes);
        if (maximumArtifactBytes <= excludedBytes)
            throw new InvalidDataException("The artifact byte budget must leave room beyond the fixed component.");
        if (maximumOptimizationBytes is not long optimization)
            return maximumArtifactBytes;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(optimization);
        return Math.Min(optimization, maximumArtifactBytes - excludedBytes) + excludedBytes;
    }

    internal ulong ApplyNormalizedGrowthLimit(ulong normalizedSerializedBytes, double percent) =>
        ApplyGrowthLimit(normalizedSerializedBytes, percent, checked((ulong)_excludedBytes));

    internal static ulong ApplySerializedGrowthLimit(ulong serializedBytes, double percent) =>
        ApplyGrowthLimit(serializedBytes, percent, 0);

    internal static ulong ResolveNearBaselineUpperBound(
        ulong lowerAnchorBytes, ulong upperAnchorBytes, double growthPercent, DiscoveryResourceObjective? objective = null)
    {
        ulong growthLimit = objective == null
            ? ApplySerializedGrowthLimit(lowerAnchorBytes, growthPercent)
            : objective.ApplyNormalizedGrowthLimit(lowerAnchorBytes, growthPercent);
        return Math.Min(upperAnchorBytes, growthLimit);
    }

    internal static ulong ResolveSourcePreservedNearBaselineUpperBound(
        ulong lowerAnchorBytes, ulong upperAnchorBytes, double growthPercent, ulong verifiedExcludedBytes) =>
        Math.Min(upperAnchorBytes, ApplyGrowthLimit(lowerAnchorBytes, growthPercent, verifiedExcludedBytes));

    private static ulong ApplyGrowthLimit(ulong serializedBytes, double percent, ulong excludedBytes)
    {
        if (excludedBytes > 0 && serializedBytes <= excludedBytes)
            throw new ArgumentOutOfRangeException(nameof(serializedBytes), "Size estimate must exceed the excluded bytes.");
        if (percent <= 0d)
            return serializedBytes;

        double limit = (serializedBytes - excludedBytes) * (1d + percent / 100d);
        if (limit >= ulong.MaxValue - excludedBytes)
            return ulong.MaxValue;

        return (ulong)Math.Round(limit, MidpointRounding.AwayFromZero) + excludedBytes;
    }

    private static readonly IReadOnlyDictionary<string, ProtectedTensor> EmptyComponent =
        new Dictionary<string, ProtectedTensor>(StringComparer.Ordinal);
}
