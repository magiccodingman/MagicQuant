using System.Buffers;
using System.Security.Cryptography;
using System.Text.Json;

namespace MagicQuant.Services;

internal sealed record QualifiedComponentPayload(
    string AuthoritativeSourceSha256,
    IReadOnlyDictionary<string, ProtectedTensor> Tensors,
    JsonElement TensorOptions);

/// <summary>Inserts qualified bytes into a staging artifact whose tensor layout has already been built.</summary>
internal static class QualifiedComponentPayloadService
{
    private const int BufferSize = 1024 * 1024;

    public static async Task InsertAsync(
        string componentFile,
        GgufTensorReadResult componentMetadata,
        string stagingFile,
        GgufTensorReadResult stagingMetadata,
        GgufTensorReadResult authoritativeMetadata,
        string authoritativeSourceSha256,
        QualifiedComponentPayload qualification,
        CancellationToken cancellationToken)
    {
        if (qualification.AuthoritativeSourceSha256.Length != 64 ||
            !qualification.AuthoritativeSourceSha256.All(Uri.IsHexDigit) ||
            !string.Equals(qualification.AuthoritativeSourceSha256, authoritativeSourceSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("A qualified component can only be used with its authoritative checkpoint.");
        if (string.Equals(Path.GetFullPath(componentFile), Path.GetFullPath(stagingFile),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new InvalidDataException("Component and staging artifact must be separate files.");
        if (qualification.Tensors.Count == 0)
            throw new InvalidDataException("Qualified component has no tensors.");
        if (!JsonElement.DeepEquals(qualification.TensorOptions, componentMetadata.ProtectedOptions) ||
            !JsonElement.DeepEquals(qualification.TensorOptions, stagingMetadata.ProtectedOptions))
            throw new InvalidDataException("Qualified component tensor options do not match the staging artifact.");

        await using var component = new FileStream(componentFile, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.Asynchronous);
        await using var staging = new FileStream(stagingFile, FileMode.Open, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.Asynchronous);
        _ = ModelResourceFootprint.Measure(component.Length, componentMetadata, qualification.Tensors);

        var regions = new List<(long Source, long Destination, ProtectedTensor Tensor)>();
        foreach (var (name, tensor) in qualification.Tensors)
        {
            if (authoritativeMetadata.ProtectedTensors.ContainsKey(name))
                throw new InvalidDataException($"Qualified tensor '{name}' conflicts with source-immutable ownership.");
            if (!authoritativeMetadata.TensorShapes.TryGetValue(name, out var sourceShape) || sourceShape != tensor.Shape ||
                !stagingMetadata.ProtectedTensors.TryGetValue(name, out var actual) ||
                actual.Scheme != tensor.Scheme || actual.Shape != tensor.Shape || actual.ByteCount != tensor.ByteCount ||
                !stagingMetadata.TensorPayloadBytes.TryGetValue(name, out long stagingLength) ||
                stagingLength != tensor.ByteCount ||
                !componentMetadata.TensorPayloadOffsets.TryGetValue(name, out long sourceOffset) ||
                !stagingMetadata.TensorPayloadOffsets.TryGetValue(name, out long stagingOffset) ||
                sourceOffset < 0 || sourceOffset > component.Length - tensor.ByteCount ||
                stagingOffset < 0 || stagingOffset > staging.Length - tensor.ByteCount)
                throw new InvalidDataException($"Qualified tensor '{name}' does not match the output layout.");

            regions.Add((sourceOffset, stagingOffset, tensor));
        }

        long previousEnd = 0;
        foreach (var region in regions.OrderBy(region => region.Destination))
        {
            if (region.Destination < previousEnd)
                throw new InvalidDataException("Qualified tensor output regions overlap.");
            previousEnd = region.Destination + region.Tensor.ByteCount;
        }

        byte[] buffer = ArrayPool<byte>.Shared.Rent(BufferSize);
        try
        {
            foreach (var region in regions)
            {
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                component.Position = region.Source;
                staging.Position = region.Destination;
                long remaining = region.Tensor.ByteCount;
                while (remaining > 0)
                {
                    var block = buffer.AsMemory(0, (int)Math.Min(BufferSize, remaining));
                    await component.ReadExactlyAsync(block, cancellationToken);
                    hash.AppendData(block.Span);
                    await staging.WriteAsync(block, cancellationToken);
                    remaining -= block.Length;
                }

                if (!string.Equals(Convert.ToHexString(hash.GetHashAndReset()), region.Tensor.Sha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Qualified tensor payload changed during insertion. Discard the staging artifact.");
            }

            await staging.FlushAsync(cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }
}
