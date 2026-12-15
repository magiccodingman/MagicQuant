using System.Collections.Concurrent;
using System.Globalization;
using System.Security.Cryptography;
using MagicQuant.Helpers;
using MagicQuant.Runtime;
using MQ.DB;

namespace MagicQuant.Services;

// The partial native route is qualified separately from full-artifact policy planning.
internal sealed class NativeTensorPackEncoder(PythonManager python, TensorInventoryStore store)
{
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> InFlight = new(StringComparer.Ordinal);

    public async Task<TensorInventoryLocation> EncodeDenseAsync(IndexedTensorSource source, string revision,
        string tensorName, string targetType, string? matrixPath, int threads, string packDirectory,
        string scratchDirectory, CancellationToken ct, string? expectedPayloadSha256 = null)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("encoding.prepare");
        var tensor = source.Tensors.Single(t => t.Name == tensorName);
        string type = targetType.ToUpperInvariant();
        ValidateGeometry(tensor, type, threads);
        if (!source.Tensors.Any(t => t.Name != tensorName))
            throw new InvalidDataException("Partial encoding requires an inventoried authoritative GGUF.");
        string executable = Path.Combine(Cache.LlamaBin!, OperatingSystem.IsWindows() ? "llama-quantize.exe" : "llama-quantize");
        string encoderHash = await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true);
        string? matrixHash = matrixPath is null ? null : await BenchmarkEvidenceService.HashGraphInputAsync(matrixPath, ct);
        var request = CreateRequest(source, revision, tensor, type, encoderHash, matrixHash, threads);
        string key = request.Identify().Sha256;
        string destination = Path.GetFullPath(Path.Combine(packDirectory, key + ".gguf"));
        // Gate by the encoding contract so workers sharing an inventory can reuse
        // the published result even when they planned different pack directories.
        var gate = InFlight.GetOrAdd(key, _ => new SemaphoreSlim(1, 1));
        using (MagicQuant.Runtime.PipelineTrace.Begin("queue.encoding-contract"))
            await gate.WaitAsync(ct);
        try
        {
            using var processClaim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync($"encoding-contract:{key}", ct);
            var encodedLocation = await FindVerifiedEncodingAsync(store.FindEncoding(request), ct);
            if (encodedLocation != null)
            {
                trace?.SetOutcome(new { cacheHit = true, contract = key, encodedBytes = encodedLocation.Tensor.Length });
                return encodedLocation;
            }

            Directory.CreateDirectory(packDirectory);
            Directory.CreateDirectory(scratchDirectory);
            string work = Path.Combine(scratchDirectory, $"encode-{Guid.NewGuid():N}");
            Directory.CreateDirectory(work);
            string output = Path.Combine(Path.GetDirectoryName(destination)!, $".{Guid.NewGuid():N}.partial.gguf");
            try
            {
                string partialSource = Path.Combine(work, "source.gguf");
                var recipe = store.ComposeRecipe(source.Sha256, new Dictionary<string, string>(), new HashSet<string>());
                await new TensorRecipeExporter(python, store).WriteUnretainedPackAsync(recipe.Sha256,
                    new HashSet<string>(StringComparer.Ordinal) { tensor.Name }, partialSource, work, ct);
                var arguments = new List<string> { "--pure" };
                if (matrixPath is not null)
                    arguments.AddRange(["--imatrix", matrixPath]);
                arguments.AddRange([partialSource, output, type, threads.ToString(CultureInfo.InvariantCulture)]);
                var result = await new ProcessRunner().RunAsync(new NativeCommand(executable, arguments).CreateStartInfo(),
                    ct: ct);
                if (!result.Success)
                    throw new InvalidOperationException($"Native single-tensor encoding failed (exit code {result.ExitCode}).");

                var reader = new GgufMetadataReader(python);
                var metadata = await reader.ReadAsync(output, work, ct, fingerprintProtectedPayloads: false);
                var written = await TensorInventorySourceReader.ReadAsync(output, metadata, ct);
                var encoded = written.Tensors.Single();
                if (encoded.Name != tensor.Name || encoded.Type != type || encoded.Shape != tensor.Shape ||
                    (expectedPayloadSha256 != null && encoded.Sha256 != expectedPayloadSha256))
                    throw new InvalidDataException("Native encoding changed the selected tensor contract.");
                if (encoderHash != await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true) ||
                    (matrixPath is not null && matrixHash != await BenchmarkEvidenceService.HashGraphInputAsync(matrixPath, ct)))
                    throw new InvalidDataException("Encoder or imatrix changed during the tensor encoding.");
                ct.ThrowIfCancellationRequested();
                var retained = await RetainVerifiedOutputAsync(written, destination, request, ct);
                trace?.SetOutcome(new { cacheHit = false, contract = key, encodedBytes = retained.Tensor.Length,
                    duplicateFile = retained.Path != destination });
                return retained;
            }
            finally
            {
                File.Delete(output);
                Directory.Delete(work, recursive: true);
            }
        }
        finally
        {
            gate.Release();
        }
    }

    internal static async Task<TensorInventoryLocation?> FindVerifiedEncodingAsync(
        IEnumerable<TensorInventoryLocation> locations, CancellationToken ct)
    {
        Exception? conflict = null;
        foreach (var location in locations.DistinctBy(item => (item.Path, item.LastWriteUtc, item.Tensor.Offset)))
        {
            ct.ThrowIfCancellationRequested();
            if (!File.Exists(location.Path))
                continue;
            try
            {
                await location.CopyVerifiedAsync(Stream.Null, ct);
                return location;
            }
            catch (FileNotFoundException) { }
            catch (DirectoryNotFoundException) { }
            catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException)
            {
                conflict ??= ex;
            }
        }

        if (conflict != null)
            throw new InvalidDataException("No retained copy of the encoding passed verification.", conflict);
        return null;
    }

    internal async Task<TensorInventoryLocation> RetainVerifiedOutputAsync(IndexedTensorSource staged,
        string destination, TensorEncodingContract request, CancellationToken ct)
    {
        using var publication = await ScratchDeviceWriterLease.AcquireScopedKeyAsync($"encoding-artifact:{staged.Sha256}", ct);
        var tensor = staged.Tensors.Single();
        IndexedTensorSource? retained = null;
        foreach (var location in store.Locate(staged.Sha256, tensor.Name)
            .Where(location => location.Revision.StartsWith("generated:", StringComparison.Ordinal))
            .DistinctBy(location => location.Path))
        {
            ct.ThrowIfCancellationRequested();
            var file = new FileInfo(location.Path);
            if (!file.Exists || file.Length != staged.Length || file.LastWriteTimeUtc != location.LastWriteUtc)
                continue;

            try
            {
                if (await BenchmarkEvidenceService.HashGraphInputAsync(file.FullName, ct) != staged.Sha256)
                    continue;
                file.Refresh();
                if (!file.Exists || file.Length != staged.Length || file.LastWriteTimeUtc != location.LastWriteUtc)
                    continue;
                retained = staged with { Path = file.FullName, LastWriteUtc = file.LastWriteTimeUtc };
                break;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // An unavailable alternate does not prevent publishing verified fresh bytes.
            }
        }

        ct.ThrowIfCancellationRequested();
        retained ??= await PublishVerifiedOutputAsync(staged, destination, ct);
        string key = request.Identify().Sha256;
        store.RegisterSource(retained, $"generated:{key}");
        store.RegisterEncoding(request, retained.Sha256, tensor.Name);
        return store.Locate(retained.Sha256, tensor.Name).First(location => location.Path == retained.Path);
    }

    internal static async Task<IndexedTensorSource> PublishVerifiedOutputAsync(
        IndexedTensorSource staged, string destination, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        try
        {
            File.Move(staged.Path, destination, overwrite: false);
            return staged with { Path = destination };
        }
        catch (IOException) when (File.Exists(destination))
        {
            // A previous process may have published the pack before recording its
            // inventory transaction. Only an independently reproduced match is adopted.
            var stamp = new FileInfo(destination);
            long length = stamp.Length;
            var modified = stamp.LastWriteTimeUtc;
            if (length != staged.Length)
                throw new InvalidDataException("An unregistered tensor pack has a conflicting size.");
            await using var file = File.OpenRead(destination);
            string hash = Convert.ToHexStringLower(await SHA256.HashDataAsync(file, ct));
            stamp.Refresh();
            if (!stamp.Exists || stamp.Length != length || stamp.LastWriteTimeUtc != modified || hash != staged.Sha256)
                throw new InvalidDataException("An unregistered tensor pack conflicts with a fresh encoding.");
            return staged with { Path = destination, LastWriteUtc = modified };
        }
    }

    internal static TensorEncodingContract CreateRequest(IndexedTensorSource source, string revision,
        IndexedTensor tensor, string type, string encoderSha256, string? matrixSha256, int threads)
    {
        string optionsHash = BenchmarkEvidenceService.HashJson(new
        {
            Method = "native-pure-one-dense-tensor-v1",
            Threads = threads,
        });
        return new(source.Sha256, revision, tensor.Name, tensor.Sha256, type, encoderSha256, optionsHash, matrixSha256, []);
    }

    internal static void ValidateGeometry(IndexedTensor tensor, string targetType, int threads)
    {
        string[] shape = tensor.Shape.Split(',');
        int blockSize = targetType switch
        {
            "Q8_0" => 32,
            "Q6_K" => 256,
            _ => 0,
        };
        if (threads < 1 || tensor.Type != "BF16" || shape.Length != 2 || blockSize == 0 ||
            !long.TryParse(shape[0], NumberStyles.None, CultureInfo.InvariantCulture, out long width) ||
            !long.TryParse(shape[1], NumberStyles.None, CultureInfo.InvariantCulture, out long rows) ||
            width <= 0 || rows <= 0 || width % blockSize != 0)
            throw new InvalidDataException("This dense BF16 tensor shape or target type is not qualified for partial encoding.");
    }
}
