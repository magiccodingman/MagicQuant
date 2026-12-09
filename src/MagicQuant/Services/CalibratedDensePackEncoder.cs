using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed class CalibratedDensePackEncoder(PythonManager python, TensorInventoryStore store)
{
    internal async Task<IReadOnlyDictionary<string, string>> ResolveAsync(IndexedTensorSource source,
        string architecture, IReadOnlyDictionary<string, string> types, IReadOnlySet<string> protectedNames,
        string library, string matrix, string encoderIdentity, int threads, string packDirectory,
        string workingDirectory, CancellationToken ct,
        IReadOnlyDictionary<string, string>? expectedPayloads = null, SemaphoreSlim? cpuPermit = null)
    {
        using var trace = PipelineTrace.Begin("encoding.calibrated-batch");
        if (!OperatingSystem.IsLinux() || threads < 1 || types.Count != source.Tensors.Count ||
            source.Tensors.Any(t => !types.ContainsKey(t.Name)))
            throw new InvalidDataException("The calibrated dense plan does not match the prepared source.");

        var changed = source.Tensors.Where(t => types[t.Name] != t.Type).ToArray();
        if (changed.Any(t => protectedNames.Contains(t.Name) ||
            !CalibratedDenseEncodingScope.Supports(architecture, t, types[t.Name])))
            throw new InvalidDataException("The calibrated plan changes a protected or unsupported tensor.");

        string matrixSha = await BenchmarkEvidenceService.HashGraphInputAsync(matrix, ct);
        string librarySha = await BenchmarkEvidenceService.HashGraphInputAsync(library, ct);
        string recipeEncoder = BenchmarkEvidenceService.HashJson(new { encoderIdentity, librarySha });
        string options = BenchmarkEvidenceService.HashJson(new { Method = "ggml-dense-f32-imatrix-v1", threads });
        var contracts = changed.ToDictionary(t => t.Name, t => new TensorEncodingContract(source.Sha256,
            $"sha256:{source.Sha256}", t.Name, t.Sha256, types[t.Name], recipeEncoder, options, matrixSha, []),
            StringComparer.Ordinal);

        // Claims for one source serialize overlapping batches across campaigns.
        // The pack is fully published before its encodings become available.
        using var claim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(
            $"calibrated-dense-pack:{source.Sha256}", ct);
        var resolved = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var contract in contracts.Values)
        {
            var known = await NativeTensorPackEncoder.FindVerifiedEncodingAsync(store.FindEncoding(contract), ct);
            if (known is not null)
            {
                VerifyExpectedPayload(known.Tensor, expectedPayloads);
                resolved.Add(contract.TensorName, known.SourceSha256);
            }
        }
        var missing = changed.Where(t => !resolved.ContainsKey(t.Name)).ToArray();
        if (missing.Length == 0)
        {
            trace?.SetOutcome(new { hits = resolved.Count, misses = 0, bytes = 0 });
            return resolved;
        }

        Directory.CreateDirectory(packDirectory);
        System.Net.Sockets.Socket? writerClaim;
        using (PipelineTrace.Begin("queue.encoding-writer"))
            writerClaim = await ScratchDeviceWriterLease.AcquireAsync(packDirectory, ct);
        using var writer = writerClaim;
        string stage = Path.Combine(packDirectory, $".{Guid.NewGuid():N}.partial.gguf");
        string work = Path.Combine(workingDirectory, $"dense-{Guid.NewGuid():N}");
        Directory.CreateDirectory(work);
        try
        {
            string script = Path.Combine(work, "encode.py");
            using (var resource = typeof(CalibratedDensePackEncoder).Assembly
                       .GetManifestResourceStream("MagicQuant.TensorGraph.encode_dense.py")
                   ?? throw new InvalidOperationException("Calibrated dense encoder resource is missing."))
            await using (var output = File.Create(script))
                await resource.CopyToAsync(output, ct);

            string input = Path.Combine(work, "input.json");
            string? timing = trace != null ? Path.Combine(work, "timing.json") : null;
            await File.WriteAllTextAsync(input, JsonSerializer.Serialize(new
            {
                Source = source.Path,
                Matrix = matrix,
                Library = library,
                Output = stage,
                Threads = threads,
                Timing = timing,
                Tensors = missing.Select(t => new { t.Name, Type = types[t.Name], SourceSha256 = t.Sha256 })
            }), ct);
            if (cpuPermit != null)
            {
                using (PipelineTrace.Begin("queue.encoding-cpu"))
                    await cpuPermit.WaitAsync(ct);
            }
            try
            {
                await python.RunPythonScriptAsync(script, [input], ct: ct);
            }
            finally
            {
                cpuPermit?.Release();
            }
            var metadata = await new GgufMetadataReader(python).ReadAsync(stage, work, ct,
                fingerprintProtectedPayloads: false);
            var indexed = await TensorInventorySourceReader.ReadAsync(stage, metadata, ct);
            var plan = missing.ToDictionary(t => t.Name, StringComparer.Ordinal);
            if (indexed.Tensors.Count != plan.Count || indexed.Tensors.Any(t =>
                !plan.TryGetValue(t.Name, out var original) || original.Shape != t.Shape || types[t.Name] != t.Type))
                throw new InvalidDataException("The encoded pack does not match the admitted tensor plan.");

            foreach (var tensor in indexed.Tensors)
                VerifyExpectedPayload(tensor, expectedPayloads);

            if (matrixSha != await BenchmarkEvidenceService.HashGraphInputAsync(matrix, ct) ||
                librarySha != await BenchmarkEvidenceService.HashGraphInputAsync(library, ct))
                throw new InvalidDataException("The calibrated encoder or imatrix changed during encoding.");

            string destination = Path.Combine(packDirectory, $"{indexed.Sha256}.gguf");
            var retained = await NativeTensorPackEncoder.PublishVerifiedOutputAsync(indexed, destination, ct);
            store.RegisterSource(retained, $"calibrated-dense:{indexed.Sha256}");
            foreach (var tensor in indexed.Tensors)
            {
                store.RegisterEncoding(contracts[tensor.Name], retained.Sha256, tensor.Name);
                resolved.Add(tensor.Name, retained.Sha256);
            }
            if (trace != null)
            {
                JsonElement? native = null;
                try
                {
                    using var nativeTiming = JsonDocument.Parse(await File.ReadAllTextAsync(timing!, ct));
                    native = nativeTiming.RootElement.Clone();
                }
                catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
                {
                    // A missing diagnostic never invalidates an attested pack.
                }
                trace.SetOutcome(new { hits = changed.Length - missing.Length, misses = missing.Length,
                    bytes = retained.Length, native });
            }
            return resolved;
        }
        finally
        {
            File.Delete(stage);
            Directory.Delete(work, recursive: true);
        }
    }

    private static void VerifyExpectedPayload(IndexedTensor tensor, IReadOnlyDictionary<string, string>? expected)
    {
        if (expected != null && (!expected.TryGetValue(tensor.Name, out string? hash) || hash != tensor.Sha256))
            throw new InvalidDataException($"Calibrated encoding differs from the verified ordinary payload for '{tensor.Name}'.");
    }
}
