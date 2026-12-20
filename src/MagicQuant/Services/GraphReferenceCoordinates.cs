using System.Buffers.Binary;
using System.Security.Cryptography;

namespace MagicQuant.Services;

/// <summary>Projects the matching position-recorder coordinates from llama-perplexity reference logits.</summary>
internal static class GraphReferenceCoordinates
{
    public static async Task<string> ReadAsync(string referencePath, int? maximumChunks, CancellationToken ct)
    {
        await using var stream = File.OpenRead(referencePath);
        byte[] header = new byte[20];
        await stream.ReadExactlyAsync(header, ct);
        if (!header.AsSpan(0, 8).SequenceEqual("_logits_"u8))
            throw new InvalidDataException("Unsupported reference logits format.");

        int context = BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(8));
        int vocabulary = BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(12));
        int storedChunks = BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(16));
        int chunks = Math.Min(storedChunks, maximumChunks ?? storedChunks);
        long positions = (long)chunks * (context / 2 - 1);
        if (context < 4 || context % 2 != 0 || vocabulary < 1 || chunks < 1 ||
            positions is < 1 or > int.MaxValue || (long)context * storedChunks > (stream.Length - 20) / 4)
            throw new InvalidDataException("Invalid reference logits token coordinates.");

        byte[] coordinates = new byte[16];
        BinaryPrimitives.WriteInt32LittleEndian(coordinates, context);
        BinaryPrimitives.WriteInt32LittleEndian(coordinates.AsSpan(4), chunks);
        BinaryPrimitives.WriteInt32LittleEndian(coordinates.AsSpan(8), vocabulary);
        BinaryPrimitives.WriteInt32LittleEndian(coordinates.AsSpan(12), (int)positions);

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(coordinates);
        byte[] buffer = new byte[64 * 1024];
        for (long remaining = 4L * context * chunks; remaining > 0;)
        {
            int count = (int)Math.Min(remaining, buffer.Length);
            await stream.ReadExactlyAsync(buffer.AsMemory(0, count), ct);
            hash.AppendData(buffer, 0, count);
            remaining -= count;
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}
