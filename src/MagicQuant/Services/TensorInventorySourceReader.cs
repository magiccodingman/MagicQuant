using System.Buffers;
using System.Security.Cryptography;

namespace MagicQuant.Services;

internal sealed record IndexedTensor(string Name, string Type, string Shape, long Offset, long Length, string Sha256);
internal sealed record IndexedTensorSource(string Path, long Length, DateTime LastWriteUtc, string Sha256,
    string DirectorySha256, IReadOnlyList<IndexedTensor> Tensors);

internal static class TensorInventorySourceReader
{
    public static async Task<IndexedTensorSource> ReadAsync(
        string path, GgufTensorReadResult metadata, CancellationToken cancellationToken = default)
    {
        path = PathSafety.ResolveFilePath(path);
        if (metadata.Error is not null || metadata.TensorNames.Count == 0)
            throw new InvalidDataException("A complete GGUF tensor directory is required.");

        var names = new HashSet<string>(StringComparer.Ordinal);
        var directory = metadata.TensorNames.Select(name =>
        {
            if (string.IsNullOrWhiteSpace(name) || !names.Add(name) ||
                !metadata.TensorTypes.TryGetValue(name, out var type) || string.IsNullOrWhiteSpace(type) ||
                !metadata.TensorShapes.TryGetValue(name, out var shape) || string.IsNullOrWhiteSpace(shape) ||
                !metadata.TensorPayloadOffsets.TryGetValue(name, out long offset) ||
                !metadata.TensorPayloadBytes.TryGetValue(name, out long size))
                throw new InvalidDataException($"Incomplete or duplicate tensor record: {name}");
            return (Name: name, Type: type, Shape: shape, Offset: offset, Length: size);
        }).OrderBy(t => t.Offset).ToArray();

        var info = new FileInfo(path);
        long length = info.Length;
        DateTime writeTime = info.LastWriteTimeUtc;
        long cursor = 0;
        foreach (var tensor in directory)
        {
            if (tensor.Offset < cursor || tensor.Offset > length || tensor.Length <= 0 ||
                tensor.Length > length - tensor.Offset || tensor.Offset == 0)
                throw new InvalidDataException($"Invalid GGUF extent: {tensor.Name}");
            cursor = tensor.Offset + tensor.Length;
        }

        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 0, FileOptions.Asynchronous | FileOptions.SequentialScan);
        using var whole = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var segment = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = ArrayPool<byte>.Shared.Rent(1024 * 1024);
        try
        {
            await HashRangeAsync(directory[0].Offset, segment);
            string directoryHash = ReadHash(segment);
            var tensors = new List<IndexedTensor>(directory.Length);
            foreach (var tensor in directory)
            {
                await HashRangeAsync(tensor.Offset - stream.Position);
                await HashRangeAsync(tensor.Length, segment);
                tensors.Add(new(tensor.Name, tensor.Type, tensor.Shape, tensor.Offset, tensor.Length, ReadHash(segment)));
            }
            await HashRangeAsync(length - stream.Position);
            info.Refresh();
            if (stream.Length != length || !info.Exists || info.Length != length || info.LastWriteTimeUtc != writeTime)
                throw new IOException("GGUF source changed during indexing.");
            return new(path, length, writeTime, ReadHash(whole), directoryHash, tensors);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }

        async Task HashRangeAsync(long remaining, IncrementalHash? range = null)
        {
            while (remaining > 0)
            {
                int count = (int)Math.Min(buffer.Length, remaining);
                await stream.ReadExactlyAsync(buffer.AsMemory(0, count), cancellationToken);
                whole.AppendData(buffer, 0, count);
                range?.AppendData(buffer, 0, count);
                remaining -= count;
            }
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(string Stamp, long Length), string> Prefixes = new();

    internal static async Task<string> HashPrefixAsync(string path, long length, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (LinuxEvidenceFileStamp.Read(path) is not string stamp)
            return await ReadPrefixAsync(path, length, ct);
        if (Prefixes.TryGetValue((stamp, length), out var digest)) return digest;
        digest = await ReadPrefixAsync(path, length, ct);
        if (LinuxEvidenceFileStamp.Read(path) != stamp)
            throw new IOException($"Directory changed during verification: {path}");
        Prefixes.TryAdd((stamp, length), digest);
        return digest;
    }

    private static async Task<string> ReadPrefixAsync(string path, long length, CancellationToken ct)
    {
        await using var source = File.OpenRead(path);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(1024 * 1024);
        try
        {
            while (length > 0)
            {
                int count = (int)Math.Min(length, buffer.Length);
                await source.ReadExactlyAsync(buffer.AsMemory(0, count), ct);
                hash.AppendData(buffer, 0, count);
                length -= count;
            }
            return Convert.ToHexStringLower(hash.GetHashAndReset());
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static string ReadHash(IncrementalHash hash) =>
        Convert.ToHexStringLower(hash.GetHashAndReset());
}
