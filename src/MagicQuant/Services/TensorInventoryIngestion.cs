namespace MagicQuant.Services;

internal sealed class TensorInventoryIngestion(GgufMetadataReader reader, TensorInventoryStore store)
{
    public async Task<IndexedTensorSource> RegisterLocalAsync(
        string path, string? revision, string workingDirectory, CancellationToken ct)
    {
        path = Path.GetFullPath(path);
        var source = new FileInfo(path);
        long length = source.Length;
        DateTime lastWriteUtc = source.LastWriteTimeUtc;
        var metadata = await reader.ReadAsync(path, workingDirectory, ct, fingerprintProtectedPayloads: false);
        var index = await TensorInventorySourceReader.ReadAsync(path, metadata, ct);
        if (index.Length != length || index.LastWriteUtc != lastWriteUtc)
            throw new IOException("GGUF source changed between directory reading and indexing.");

        ct.ThrowIfCancellationRequested();
        store.RegisterSource(index, revision ?? $"sha256:{index.Sha256}");
        return index;
    }
}
