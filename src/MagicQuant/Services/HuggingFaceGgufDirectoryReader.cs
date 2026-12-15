namespace MagicQuant.Services;

internal sealed record PinnedGgufDirectory(HuggingFacePinnedObject Source, long BytesFetched,
    string DirectorySha256, GgufTensorReadResult Metadata);

internal sealed class HuggingFaceGgufDirectoryReader(HuggingFacePinnedRangeReader remote, GgufMetadataReader reader)
{
    private const int InitialPrefixBytes = 1024 * 1024;
    private const int MaximumPrefixBytes = 64 * 1024 * 1024;

    public async Task<PinnedGgufDirectory> ReadAsync(HuggingFacePinnedObject source, string workingDirectory,
        CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux())
            throw new PlatformNotSupportedException("Selective directory staging requires a sparse Linux file.");
        Directory.CreateDirectory(workingDirectory);
        string sparse = Path.Combine(workingDirectory, $".remote-directory-{Guid.NewGuid():N}.gguf");
        try
        {
            long fetched = 0;
            long cap = Math.Min(source.Length, MaximumPrefixBytes);
            long prefix = Math.Min(cap, InitialPrefixBytes);
            for (;;)
            {
                await using (var file = new FileStream(sparse, FileMode.OpenOrCreate, FileAccess.ReadWrite,
                                 FileShare.None, bufferSize: 0, FileOptions.Asynchronous))
                {
                    file.Position = fetched;
                    await remote.CopyDirectoryIntervalAsync(source, fetched, prefix - fetched, file, ct);
                    // gguf-py maps the file and checks the extents. Unfetched bytes are
                    // holes and must never be read or exposed as tensor payloads.
                    file.SetLength(source.Length);
                }
                fetched = prefix;
                bool complete;
                await using (var header = File.OpenRead(sparse))
                    complete = GgufDirectoryBoundary.IsComplete(header, fetched);
                if (complete)
                {
                    var metadata = await reader.ReadAsync(sparse, workingDirectory, ct,
                        fingerprintProtectedPayloads: false);
                    long directoryLength = ValidateDirectory(metadata, source.Length, fetched);
                    if (directoryLength > 0)
                        return new(source, fetched, await TensorInventorySourceReader.HashPrefixAsync(sparse, directoryLength, ct), metadata);
                }
                if (prefix == cap)
                    throw new InvalidDataException("No complete GGUF directory was found within the selective import prefix.");
                prefix = Math.Min(cap, prefix * 2);
            }
        }
        finally
        {
            File.Delete(sparse);
        }
    }

    internal static long ValidateDirectory(GgufTensorReadResult metadata, long objectLength, long bytesFetched)
    {
        if (metadata.TensorNames.Count == 0 ||
            (string.IsNullOrWhiteSpace(metadata.Architecture) && metadata.SplitIndex is not > 0))
            return 0;
        var names = new HashSet<string>(StringComparer.Ordinal);
        var ranges = new List<(long Offset, long Length)>(metadata.TensorNames.Count);
        foreach (string name in metadata.TensorNames)
        {
            if (!names.Add(name) || string.IsNullOrWhiteSpace(name) ||
                !metadata.TensorTypes.TryGetValue(name, out var type) || string.IsNullOrWhiteSpace(type) ||
                !metadata.TensorShapes.TryGetValue(name, out var shape) || string.IsNullOrWhiteSpace(shape) ||
                !metadata.TensorPayloadOffsets.TryGetValue(name, out long offset) ||
                !metadata.TensorPayloadBytes.TryGetValue(name, out long length) ||
                offset <= 0 || offset >= objectLength || length <= 0 || length > objectLength - offset)
                return 0;
            ranges.Add((offset, length));
        }
        ranges.Sort((left, right) => left.Offset.CompareTo(right.Offset));
        if (ranges[0].Offset > bytesFetched)
            return 0;
        for (int i = 1; i < ranges.Count; i++)
            if (ranges[i - 1].Offset + ranges[i - 1].Length > ranges[i].Offset)
                return 0;
        return ranges[0].Offset;
    }

}
