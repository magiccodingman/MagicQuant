using MagicQuant.Helpers;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

/// <summary>Publishes only missing compatible tensor ranges before scratch output is released.</summary>
internal sealed class DurableTensorPayloadStore(PythonManager python, TensorInventoryStore store)
{
    internal async Task<IReadOnlyDictionary<string, string>> RetainAsync(IndexedTensorSource artifact,
        IEnumerable<IndexedTensor> requestedTensors, string directory, string work, CancellationToken ct,
        IReadOnlyDictionary<string, TensorEncodingContract>? contracts = null)
    {
        using var trace = PipelineTrace.Begin("inventory.retain-unique-payloads");
        Directory.CreateDirectory(directory);
        using var claim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(
            $"durable-payloads:{Path.GetFullPath(directory)}", ct);
        var requested = requestedTensors.ToArray();
        var entries = requested.Select(tensor => new TensorRecipeEntry(tensor.Name, artifact.Sha256,
            tensor.Type, tensor.Shape, tensor.Length, tensor.Sha256)).ToArray();
        var existing = store.LocatePayloadBatch(entries);
        var retained = new Dictionary<string, string>(StringComparer.Ordinal);
        var unique = new List<IndexedTensor>();
        var reused = new List<(TensorEncodingContract Request, string OutputTensorName, string Source)>();
        foreach (var tensor in requested)
        {
            TensorInventoryLocation? backing = null;
            foreach (var location in existing[tensor.Name])
            {
                string? stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct);
                if (stamp != null && store.IsVerifiedLocation(location.Path, stamp, location.SourceSha256))
                {
                    backing = location;
                    break;
                }
            }
            backing ??= await NativeTensorPackEncoder.FindVerifiedEncodingAsync(existing[tensor.Name], ct);
            if (backing == null)
                unique.Add(tensor);
            else
            {
                retained.Add(tensor.Name, backing.SourceSha256);
                if (contracts != null)
                    reused.Add((contracts[tensor.Name], tensor.Name, backing.SourceSha256));
            }
        }

        long retainedBytes = 0;
        if (unique.Count != 0)
        {
            string staging = Path.Combine(directory, $".{Guid.NewGuid():N}.partial.gguf");
            try
            {
                IndexedTensorSource indexed;
                if (unique.Count == artifact.Tensors.Count && Path.GetDirectoryName(artifact.Path) == directory)
                {
                    // The complete input is already a staged compact pack on the durable filesystem.
                    indexed = artifact;
                }
                else
                {
                    long needed = checked(artifact.Tensors.Min(tensor => tensor.Offset) +
                        unique.Sum(tensor => checked(tensor.Length + 4096)));
                    if (new DriveInfo(directory).AvailableFreeSpace < needed)
                        throw new IOException("Insufficient disk space to commit the unique encoded tensor payloads.");
                    var paths = unique.ToDictionary(tensor => tensor.Name, _ => artifact.Path, StringComparer.Ordinal);
                    await new TensorRecipeExporter(python, store).RunWriterAsync(artifact.Path, artifact.DirectorySha256,
                        paths, staging, work, pack: true, measurement: null, ct);
                    var metadata = await new GgufMetadataReader(python).ReadAsync(staging, work, ct,
                        fingerprintProtectedPayloads: false);
                    indexed = await TensorInventorySourceReader.ReadAsync(staging, metadata, ct);
                    var expected = unique.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
                    if (indexed.Tensors.Count != expected.Count || indexed.Tensors.Any(tensor =>
                            !expected.TryGetValue(tensor.Name, out var original) ||
                            (tensor.Type, tensor.Shape, tensor.Length, tensor.Sha256) !=
                            (original.Type, original.Shape, original.Length, original.Sha256)))
                        throw new InvalidDataException("Durable pack bytes do not match the verified native output.");
                }

                string destination = Path.Combine(directory, indexed.Sha256 + ".gguf");
                using (var staged = new FileStream(indexed.Path, FileMode.Open, FileAccess.ReadWrite, FileShare.Read))
                    staged.Flush(flushToDisk: true);
                bool previouslyPublished = File.Exists(destination);
                var published = await NativeTensorPackEncoder.PublishVerifiedOutputAsync(indexed, destination, ct);
                DurablePublication.SyncDirectory(directory);
                string? verified = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(published.Path, ct);
                store.RegisterPack(published, $"durable-encoded:{published.Sha256}", verified,
                    contracts == null ? [] : unique.Select(tensor => (contracts[tensor.Name], tensor.Name)).ToArray());
                foreach (var tensor in unique)
                    retained.Add(tensor.Name, published.Sha256);
                retainedBytes = previouslyPublished ? 0 : published.Length;
            }
            finally
            {
                File.Delete(staging);
            }
        }

        foreach (var group in reused.GroupBy(item => item.Source, StringComparer.Ordinal))
            store.RegisterEncodings(group.Key, group.Select(item => (item.Request, item.OutputTensorName)).ToArray());
        trace?.SetOutcome(new
        {
            uniqueTensors = unique.Count,
            uniqueEncodedBytes = unique.Sum(tensor => tensor.Length),
            duplicateBytesAvoided = requested.Sum(tensor => tensor.Length) - unique.Sum(tensor => tensor.Length),
            retainedBytes,
        });
        return retained;
    }
}
