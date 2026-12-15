using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

/// <summary>Publishes only missing compatible tensor ranges before scratch output is released.</summary>
internal sealed class DurableTensorPayloadStore(PythonManager python, TensorInventoryStore store)
{
    private sealed record PendingEncoding(TensorEncodingContract Request, string TensorName);
    private sealed record PendingPack(IndexedTensorSource Source, PendingEncoding[] Encodings);

    internal static string NewStagePath(string directory) => Path.Combine(directory, $".mq-encode-{Guid.NewGuid():N}.partial.gguf");
    internal static string StageKey(string path) => $"durable-tensor-staging:{Path.GetFullPath(path)}";

    internal async Task RecoverAsync(string directory, CancellationToken ct)
    {
        if (!Directory.Exists(directory))
            return;
        using var claim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(
            $"durable-payloads:{Path.GetFullPath(directory)}", ct);
        foreach (string receipt in Directory.EnumerateFiles(directory, "*.pending-pack.json"))
        {
            ct.ThrowIfCancellationRequested();
            var pack = JsonSerializer.Deserialize<PendingPack>(await File.ReadAllTextAsync(receipt, ct))
                ?? throw new InvalidDataException("A pending tensor inventory publication is malformed.");
            if (pack.Source.Sha256 is not { Length: 64 } || !pack.Source.Sha256.All(Uri.IsHexDigit))
                throw new InvalidDataException("A pending pack publication lacks its content digest.");
            string published = Path.Combine(directory, pack.Source.Sha256 + ".gguf");
            if (pack.Source.Path != published || Path.GetFileName(receipt) != pack.Source.Sha256 + ".pending-pack.json")
                throw new InvalidDataException("A pending pack publication points outside its content-addressed location.");
            if (File.Exists(published))
            {
                string? stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(published, ct);
                if (await BenchmarkEvidenceService.HashGraphInputAsync(published, ct) != pack.Source.Sha256 ||
                    await BenchmarkEvidenceService.ReadLinuxFileStampAsync(published, ct) != stamp)
                    throw new InvalidDataException("A pending tensor pack changed before recovery.");
                var verified = pack.Source with { LastWriteUtc = File.GetLastWriteTimeUtc(published) };
                store.RegisterPack(verified, $"durable-encoded:{verified.Sha256}", stamp,
                    pack.Encodings.Select(item => (item.Request, item.TensorName)).ToArray());
                PipelineTrace.Event("inventory.recovered-pack", new { bytes = verified.Length, tensors = verified.Tensors.Count });
            }
            File.Delete(receipt);
        }

        foreach (string staging in Directory.EnumerateFiles(directory, ".mq-encode-*.partial.gguf"))
        {
            ct.ThrowIfCancellationRequested();
            if (!ScratchDeviceWriterLease.TryAcquire(StageKey(staging), out var stageClaim))
                continue;
            using (stageClaim)
            {
                long? allocated = LinuxEvidenceFileStamp.AllocatedBytes(staging);
                File.Delete(staging);
                if (allocated is > 0)
                    PipelineTrace.Event("scratch.reclaimed", new { allocatedBytes = allocated, recovered = true });
            }
        }
        DurablePublication.SyncDirectory(directory);
    }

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
            string staging = NewStagePath(directory);
            using var stageClaim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(StageKey(staging), ct);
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
                var encodings = contracts == null ? [] : unique.Select(tensor =>
                    new PendingEncoding(contracts[tensor.Name], tensor.Name)).ToArray();
                string receipt = Path.Combine(directory, indexed.Sha256 + ".pending-pack.json");
                await BenchmarkEvidenceService.AtomicWriteAsync(receipt, new PendingPack(
                    indexed with { Path = destination }, encodings), ct);
                using (var pending = new FileStream(receipt, FileMode.Open, FileAccess.ReadWrite, FileShare.Read))
                    pending.Flush(flushToDisk: true);
                DurablePublication.SyncDirectory(directory);
                bool previouslyPublished = File.Exists(destination);
                var published = await NativeTensorPackEncoder.PublishVerifiedOutputAsync(indexed, destination, ct);
                DurablePublication.SyncDirectory(directory);
                string? verified = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(published.Path, ct);
                store.RegisterPack(published, $"durable-encoded:{published.Sha256}", verified,
                    encodings.Select(item => (item.Request, item.TensorName)).ToArray());
                File.Delete(receipt);
                DurablePublication.SyncDirectory(directory);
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
