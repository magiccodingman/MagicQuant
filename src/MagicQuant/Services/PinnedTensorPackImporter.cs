using MagicQuant.Helpers;

namespace MagicQuant.Services;

/// <summary>Stages only independently identified remote tensor extents and publishes a compact local GGUF.</summary>
internal sealed class PinnedTensorPackImporter(HuggingFacePinnedRangeReader remote, PythonManager python, TensorInventoryStore store)
{
    public async Task<IndexedTensorSource> ImportAsync(PinnedGgufDonor donor, IndexedTensorSource authoritative,
        IReadOnlyDictionary<string, string> expectedPayloads, string destination, string workingDirectory, CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux())
            throw new PlatformNotSupportedException("Pinned pack staging requires sparse Linux files.");
        if (expectedPayloads.Count == 0 || expectedPayloads.Count >= authoritative.Tensors.Count ||
            expectedPayloads.Values.Any(hash => hash is not { Length: 64 } || !hash.All(Uri.IsHexDigit)))
            throw new InvalidDataException("Provide independent payload digests for a proper tensor subset.");

        var authoritativeTensors = authoritative.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        var ranges = expectedPayloads.OrderBy(pair => pair.Key, StringComparer.Ordinal).Select(pair =>
        {
            string name = pair.Key;
            var shard = donor.Shards.SingleOrDefault(item => item.Metadata.TensorTypes.ContainsKey(name));
            if (shard == null || !authoritativeTensors.TryGetValue(name, out var source) ||
                shard.Metadata.TensorShapes[name] != source.Shape)
                throw new InvalidDataException($"Pinned tensor '{name}' does not match the authoritative shape.");
            var metadata = shard.Metadata;
            var entry = new TensorRecipeEntry(name, shard.Source.ObjectSha256, metadata.TensorTypes[name], source.Shape,
                metadata.TensorPayloadBytes[name], pair.Value.ToLowerInvariant());
            return (Shard: shard, Offset: metadata.TensorPayloadOffsets[name], Entry: entry);
        }).ToArray();

        var provenance = new
        {
            Version = 1, Authoritative = authoritative.Sha256,
            Ranges = ranges.Select(item => new { item.Shard.Source, item.Shard.DirectorySha256, item.Offset, item.Entry }),
        };
        string key = BenchmarkEvidenceService.HashJson(provenance);
        destination = Path.GetFullPath(destination);
        var writer = new TensorRecipeExporter(python, store);
        var receipt = new TensorRecipe(key, authoritative.Sha256, authoritative.DirectorySha256,
            ranges.Select(item => item.Entry).ToArray());
        if (File.Exists(destination))
            return await VerifyAndRegisterAsync(destination);

        string attempt = Path.Combine(workingDirectory, $"pinned-pack-{Guid.NewGuid():N}");
        Directory.CreateDirectory(attempt);
        string stagedPack = Path.Combine(Path.GetDirectoryName(destination)!, $".{Guid.NewGuid():N}.partial.gguf");
        try
        {
            var sources = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var group in ranges.GroupBy(item => item.Shard.Source))
            {
                var shard = group.First().Shard;
                string sparse = Path.Combine(attempt, Guid.NewGuid().ToString("N") + ".gguf");
                long directoryLength = shard.Metadata.TensorPayloadOffsets.Values.Min();
                await using (var stream = new FileStream(sparse, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None))
                {
                    stream.SetLength(shard.Source.Length);
                    await remote.CopyDirectoryIntervalAsync(shard.Source, 0, directoryLength, stream, ct);
                    foreach (var range in group)
                    {
                        stream.Position = range.Offset;
                        await remote.CopyVerifiedRangeAsync(shard.Source, range.Offset, range.Entry.Length,
                            range.Entry.PayloadSha256, stream, ct);
                        sources.Add(range.Entry.TensorName, sparse);
                    }
                }
                if (await TensorInventorySourceReader.HashPrefixAsync(sparse, directoryLength, ct) != shard.DirectorySha256)
                    throw new InvalidDataException("Pinned donor directory changed before payload import.");
            }

            await writer.RunWriterAsync(authoritative.Path, authoritative.DirectorySha256, sources, stagedPack,
                attempt, pack: true, measurement: null, ct);
            var metadata = await new GgufMetadataReader(python).ReadAsync(stagedPack, attempt, ct, fingerprintProtectedPayloads: false);
            var indexed = await TensorInventorySourceReader.ReadAsync(stagedPack, metadata, ct);
            TensorRecipeExporter.VerifyPayloads(receipt, indexed);
            ct.ThrowIfCancellationRequested();
            try { File.Move(stagedPack, destination, overwrite: false); }
            catch (IOException) when (File.Exists(destination)) { return await VerifyAndRegisterAsync(destination); }

            var retained = indexed with { Path = destination };
            await RegisterAsync(retained);
            return retained;
        }
        finally
        {
            File.Delete(stagedPack);
            Directory.Delete(attempt, recursive: true);
        }

        async Task RegisterAsync(IndexedTensorSource pack)
        {
            await BenchmarkEvidenceService.AtomicWriteAsync(pack.Path + ".pinned-import.json",
                new { Key = key, provenance.Version, provenance.Authoritative, provenance.Ranges, PackSha256 = pack.Sha256 }, ct);
            store.RegisterSource(pack, $"pinned-import:{key}");
        }

        async Task<IndexedTensorSource> VerifyAndRegisterAsync(string path)
        {
            var metadata = await new GgufMetadataReader(python).ReadAsync(path, workingDirectory, ct, fingerprintProtectedPayloads: false);
            var indexed = await TensorInventorySourceReader.ReadAsync(path, metadata, ct);
            TensorRecipeExporter.VerifyPayloads(receipt, indexed);
            await RegisterAsync(indexed);
            return indexed;
        }
    }
}
