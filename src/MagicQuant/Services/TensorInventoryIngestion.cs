using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed class TensorInventoryIngestion(GgufMetadataReader reader, TensorInventoryStore store)
{
    public async Task<IndexedTensorSource> RegisterLocalAsync(
        string path, string? revision, string workingDirectory, CancellationToken ct)
    {
        using var trace = PipelineTrace.Begin("inventory.register-local");
        path = PathSafety.ResolveFilePath(path);
        string? stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(path, ct);
        var source = new FileInfo(path);
        long length = source.Length;
        DateTime lastWriteUtc = source.LastWriteTimeUtc;
        if (stamp != null && store.ReadVerifiedSource(path, stamp) is { } retained &&
            retained.Length == length && retained.LastWriteUtc == lastWriteUtc &&
            await TensorInventorySourceReader.HashPrefixAsync(path, retained.Tensors[0].Offset, ct) == retained.DirectorySha256 &&
            await BenchmarkEvidenceService.ReadLinuxFileStampAsync(path, ct) == stamp)
        {
            store.RegisterSource(retained, revision ?? $"sha256:{retained.Sha256}", stamp);
            trace?.SetOutcome(new { cacheHit = true, source = retained.Sha256, sourceBytes = retained.Length,
                verifiedPrefixBytes = retained.Tensors[0].Offset });
            return retained;
        }

        stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(path, ct);
        var metadata = await reader.ReadAsync(path, workingDirectory, ct, fingerprintProtectedPayloads: false);
        var index = await PipelineTrace.MeasureAsync("inventory.hash-source",
            () => TensorInventorySourceReader.ReadAsync(path, metadata, ct));
        if (index.Length != length || index.LastWriteUtc != lastWriteUtc ||
            (stamp != null && await BenchmarkEvidenceService.ReadLinuxFileStampAsync(path, ct) != stamp))
            throw new IOException("GGUF source changed between directory reading and indexing.");

        ct.ThrowIfCancellationRequested();
        store.RegisterSource(index, revision ?? $"sha256:{index.Sha256}", stamp);
        trace?.SetOutcome(new { cacheHit = false, source = index.Sha256, sourceBytes = index.Length });
        return index;
    }
}
