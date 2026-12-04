namespace MagicQuant.Services;

/// <summary>Serialized resource accounting. Runtime placement and VRAM need a separate measurement.</summary>
internal sealed record ModelResourceFootprint
{
    public long SerializedBytes { get; }
    public long ExcludedComponentBytes { get; }
    public long OptimizationBytes => SerializedBytes - ExcludedComponentBytes;

    private ModelResourceFootprint(long serializedBytes, long excludedComponentBytes)
    {
        SerializedBytes = serializedBytes;
        ExcludedComponentBytes = excludedComponentBytes;
    }

    public static ModelResourceFootprint Measure(
        long serializedBytes,
        GgufTensorReadResult metadata,
        IReadOnlyDictionary<string, ProtectedTensor> excludedTensors)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(serializedBytes);
        if (excludedTensors.Count == 0)
            return new ModelResourceFootprint(serializedBytes, 0);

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

        return new ModelResourceFootprint(serializedBytes, excludedBytes);
    }
}
