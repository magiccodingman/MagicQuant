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

    public ModelResourceFootprint Measure(long serializedBytes, GgufTensorReadResult metadata) =>
        ModelResourceFootprint.Measure(serializedBytes, metadata,
            _component?.Tensors ?? EmptyComponent);

    public long ProjectNormalizedEstimate(long normalizedSerializedBytes)
    {
        if (normalizedSerializedBytes <= _excludedBytes)
            throw new ArgumentOutOfRangeException(nameof(normalizedSerializedBytes), "Size estimate must exceed the excluded bytes.");
        return normalizedSerializedBytes - _excludedBytes;
    }

    private static readonly IReadOnlyDictionary<string, ProtectedTensor> EmptyComponent =
        new Dictionary<string, ProtectedTensor>(StringComparer.Ordinal);
}
