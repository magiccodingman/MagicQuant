namespace MagicQuant.Services;

/// <summary>Serialized resource accounting. Runtime placement and VRAM need a separate measurement.</summary>
internal sealed record ModelResourceFootprint
{
    public long SerializedBytes { get; }
    public long ExcludedComponentBytes { get; }
    public long OptimizationBytes => SerializedBytes - ExcludedComponentBytes;
    public long? NonComponentTensorPayloadBytes { get; }
    public long? SerializedOverheadBytes { get; }

    private ModelResourceFootprint(long serializedBytes, long excludedComponentBytes, long? tensorPayloadBytes)
    {
        SerializedBytes = serializedBytes;
        ExcludedComponentBytes = excludedComponentBytes;
        NonComponentTensorPayloadBytes = tensorPayloadBytes - excludedComponentBytes;
        SerializedOverheadBytes = serializedBytes - tensorPayloadBytes;
    }

    public static ModelResourceFootprint Measure(
        long serializedBytes,
        GgufTensorReadResult metadata,
        IReadOnlyDictionary<string, ProtectedTensor> excludedTensors)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(serializedBytes);
        long? tensorPayloadBytes = null;
        if (metadata.TensorNames.Count > 0 &&
            metadata.TensorNames.Count == metadata.TensorPayloadBytes.Count &&
            metadata.TensorNames.ToHashSet(StringComparer.Ordinal).SetEquals(metadata.TensorPayloadBytes.Keys))
        {
            if (metadata.TensorPayloadBytes.Values.Any(length => length <= 0))
                throw new InvalidDataException("Tensor payload inventory includes nonpositive lengths.");
            tensorPayloadBytes = metadata.TensorPayloadBytes.Values.Sum();
            if (tensorPayloadBytes > serializedBytes)
                throw new InvalidDataException("Tensor payload inventory exceeds the serialized artifact.");
        }

        if (excludedTensors.Count == 0)
            return new ModelResourceFootprint(serializedBytes, 0, tensorPayloadBytes);

        long excludedBytes = 0;
        foreach (var (name, expected) in excludedTensors)
        {
            if (expected.ByteCount <= 0 ||
                expected.Sha256.Length != 64 ||
                !expected.Sha256.All(Uri.IsHexDigit) ||
                !metadata.ProtectedTensors.TryGetValue(name, out var actual) ||
                actual != expected ||
                !metadata.TensorPayloadBytes.TryGetValue(name, out long length) ||
                length != expected.ByteCount)
            {
                throw new InvalidDataException($"Cannot account for excluded tensor '{name}' without matching payload evidence.");
            }

            excludedBytes = checked(excludedBytes + length);
        }

        if (excludedBytes >= serializedBytes)
            throw new InvalidDataException("Excluded tensor payloads must occupy less than the serialized artifact.");

        return new ModelResourceFootprint(serializedBytes, excludedBytes, tensorPayloadBytes);
    }
}
