using MagicQuant.Runtime;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MagicQuant.Helpers;
using Microsoft.EntityFrameworkCore;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;

namespace MagicQuant.Services;

/// <summary>
/// Fail-closed, content-based benchmark reuse. General file hashes are memoized in this process,
/// by path/length/write/creation time. Bounded rehearsals can opt into a retained authoritative digest. Artifacts
/// must not be modified in place while a campaign is running.
/// </summary>
public static class BenchmarkEvidenceService
{
    public const int SchemaVersion = 1;
    public const int DefaultTokenTarget = 32768;
    internal const string AuthoritativeDigestReceiptFileName = "authoritative-source-digest.json";
    // Bump when tensor resolution, quantizer arguments or materialization semantics change.
    // Predictor/CLI-only rebuilds must not invalidate expensive inference evidence.
    private const string QuantizationRecipeContract = "mq-quantization-recipe-v1";
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };
    private static readonly ConcurrentDictionary<string, Lazy<Task<string>>> FileHashes = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<(string Path, string Stamp, string LogHash, Guid Observation), double?> VerifiedLogMetrics = new();
    private static readonly ConcurrentDictionary<(string Path, string Stamp), double?> OrdinaryLogKld = new();
    private static readonly AsyncLocal<bool> RecordedDiagnosticRead = new();

    /// <summary>Explicit offline diagnostics may select an already measured imatrix bucket
    /// by hash. Live search still checks the active quantizer's imatrix application policy.</summary>
    public static IDisposable BeginRecordedDiagnosticRead()
    {
        bool previous = RecordedDiagnosticRead.Value;
        RecordedDiagnosticRead.Value = true;
        return new RecordedReadScope(() => RecordedDiagnosticRead.Value = previous);
    }

    private sealed class RecordedReadScope(Action restore) : IDisposable
    {
        private bool _disposed;
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            restore();
        }
    }

    public static Task<string> HashFileAsync(string path, CancellationToken ct = default) =>
        HashFileWithStampAsync(path, null, ct);

    internal static Task<string> HashGraphInputAsync(string path, CancellationToken ct = default) =>
        HashFileWithStampAsync(path, null, ct, requireFreshIdentity: true);

    internal static async Task<string> HashBenchmarkArtifactAsync(string path, CancellationToken ct)
    {
        if (Config.Current.Source.TensorInventoryDirectory != null &&
            await TryReadVerifiedInventoryDigestAsync(path, ct) is string digest)
            return digest;
        return await HashFileWithStampAsync(path, null, ct, benchmarkArtifact: true);
    }

    internal static async Task<string> HashConfiguredAuthoritativeSourceAsync(string path, CancellationToken ct)
    {
        if (Config.Current.QualifiedRehearsal?.RetainAuthoritativeDigest == true && Cache.OutputDirectory is string output)
            return await HashAuthoritativeWithReceiptAsync(path, Path.Combine(output, AuthoritativeDigestReceiptFileName), ct);

        if (Config.Current.Source.TensorInventoryDirectory == null)
            return await HashFileAsync(path, ct);
        return await TryReadVerifiedInventoryDigestAsync(path, ct) ?? await HashGraphInputAsync(path, ct);
    }

    private static readonly ConcurrentDictionary<(string, string, string), string> InventoryDigests = new();

    internal static string? PriorPlanStamp(string path, string stamp)
    {
        if (Config.Current.Source.TensorInventoryDirectory is not string root) return null;
        var key = (Path.Combine(root, "tensor-inventory.sqlite"), Path.GetFullPath(path), stamp);
        return InventoryDigests.TryGetValue(key, out var sha) ? MtpSourceMigration.For(sha)?.PreviousStamp : null;
    }

    private static async Task<string?> TryReadVerifiedInventoryDigestAsync(string path, CancellationToken ct)
    {
        string directory = Config.Current.Source.TensorInventoryDirectory!;
        path = Path.GetFullPath(path);
        string database = Path.Combine(directory, "tensor-inventory.sqlite");
        if (File.Exists(database) && await ReadLinuxFileStampAsync(path, ct) is { } stamp)
        {
            var key = (database, path, stamp);
            if (InventoryDigests.TryGetValue(key, out string? digest)) return digest;
            var store = new TensorInventoryStore(database);
            if (store.ReadVerifiedSource(path, stamp) is { } source &&
                await TensorInventorySourceReader.HashPrefixAsync(path, source.Tensors[0].Offset, ct) == source.DirectorySha256 &&
                await ReadLinuxFileStampAsync(path, ct) == stamp)
                return InventoryDigests[key] = source.Sha256;
        }

        return null;
    }

    internal static Task<string> HashReferenceLogitsAsync(string path, CancellationToken ct) =>
        Config.Current.Hardware.RetainBenchmarkReferenceDigests
            ? HashAuthoritativeWithReceiptAsync(path, path + ".digest.json", ct, referenceLogits: true)
            : HashFileWithStampAsync(path, null, ct, requireFreshIdentity: true, referenceLogits: true);

    private static async Task<string> HashFileWithStampAsync(string path, string? identityStamp, CancellationToken ct,
        bool benchmarkArtifact = false, bool requireFreshIdentity = false, bool referenceLogits = false)
    {
        string fullPath = Path.GetFullPath(path);
        var before = new FileInfo(fullPath);
        if (!before.Exists || before.Length == 0)
            throw new FileNotFoundException("Evidence input is absent or empty.", fullPath);
        string stamp = $"{fullPath}|{before.Length}|{before.LastWriteTimeUtc.Ticks}|{before.CreationTimeUtc.Ticks}";
        if (identityStamp != null)
            stamp += $"|{identityStamp}";
        string? graphStamp = requireFreshIdentity ? await ReadLinuxFileStampAsync(fullPath, ct) : null;
        if (graphStamp != null)
            stamp += $"|graph:{graphStamp}";
        bool largeFile = before.Length >= 1024L * 1024 * 1024;
        int? pacedReferenceCap = referenceLogits ? Config.Current.Hardware.BenchmarkPacedReadMib : null;
        bool uncapReference = referenceLogits && Config.Current.Hardware.UncapBenchmarkReferenceHashReads;
        bool directRead = (OperatingSystem.IsLinux() && largeFile && (pacedReferenceCap.HasValue || uncapReference)) ||
            (Config.Current.QualifiedRehearsal?.UseDirectAuthoritativeHashReads == true &&
             (identityStamp != null || (benchmarkArtifact && largeFile)));
        if (directRead)
            stamp += "|direct";
        async Task<string> ReadDigestAsync()
        {
            int? readLimit = Config.Current.QualifiedRehearsal?.MaximumHashReadMibPerSecond;
            if (pacedReferenceCap is int benchmarkCap)
                readLimit = Math.Min(readLimit ?? benchmarkCap, Math.Min(benchmarkCap, 32));
            byte[] hash;
            if (directRead)
            {
                hash = await HashDirectAsync(fullPath, before.Length,
                    uncapReference ? null : readLimit ?? throw new InvalidOperationException("Direct evidence hashing requires a read limit."), ct);
            }
            else
            {
                await using var stream = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read,
                    1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
                hash = readLimit is int limit && before.Length >= 1024L * 1024 * 1024
                    ? await HashWithReadLimitAsync(stream, limit, ct)
                    : await SHA256.HashDataAsync(stream, ct);
            }
            var after = new FileInfo(fullPath);
            if (!after.Exists || after.Length != before.Length || after.LastWriteTimeUtc != before.LastWriteTimeUtc)
                throw new IOException($"Evidence input changed while hashing: {fullPath}");
            return Convert.ToHexString(hash).ToLowerInvariant();
        }

        if (requireFreshIdentity && graphStamp == null)
            return await ReadDigestAsync();

        var task = FileHashes.GetOrAdd(stamp, _ => new Lazy<Task<string>>(ReadDigestAsync)).Value;
        try
        {
            string digest = await task.WaitAsync(ct);
            if (graphStamp != null && await ReadLinuxFileStampAsync(fullPath, ct) != graphStamp)
                throw new IOException($"Graph evidence input changed while hashing: {fullPath}");
            return digest;
        }
        catch { FileHashes.TryRemove(stamp, out _); throw; }
    }

    private sealed record AuthoritativeDigestReceipt(int SchemaVersion, string FullPath, string FileStamp, string Sha256);

    internal static async Task<string> HashAuthoritativeWithReceiptAsync(string path, string receiptPath,
        CancellationToken ct, bool requireReceipt = false, bool referenceLogits = false)
    {
        path = Path.GetFullPath(path);
        receiptPath = Path.GetFullPath(receiptPath);
        if (path == receiptPath)
            throw new InvalidOperationException("An authoritative digest receipt must be separate from the source model.");
        string? stamp = await ReadLinuxFileStampAsync(path, ct);
        if (stamp == null)
        {
            if (referenceLogits)
                return await HashFileWithStampAsync(path, null, ct, requireFreshIdentity: true, referenceLogits: true);
            if (requireReceipt || Config.Current.QualifiedRehearsal?.UseDirectAuthoritativeHashReads == true)
                throw new IOException("Unable to identify the local source file for a retained digest.");
            return await HashFileAsync(path, ct);
        }

        if (File.Exists(receiptPath) &&
            (new FileInfo(receiptPath).Length > 64 * 1024 || await ReadLinuxFileStampAsync(receiptPath, ct) == stamp))
        {
            if (referenceLogits)
                return await HashFileWithStampAsync(path, null, ct, requireFreshIdentity: true, referenceLogits: true);
            throw new IOException("The configured digest receipt location is occupied by a non-receipt file.");
        }

        try
        {
            if (File.Exists(receiptPath))
            {
                var receipt = JsonSerializer.Deserialize<AuthoritativeDigestReceipt>(await File.ReadAllTextAsync(receiptPath, ct));
                if (receipt is { SchemaVersion: 1 } && receipt.FullPath == path && IsSha256(receipt.Sha256))
                {
                    if (receipt.FileStamp == stamp && await ReadLinuxFileStampAsync(path, ct) == stamp)
                        return receipt.Sha256;
                }
                else if (referenceLogits)
                {
                    return await HashFileWithStampAsync(path, null, ct, requireFreshIdentity: true, referenceLogits: true);
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            // An unreadable reference cache must not prevent scoring or be overwritten.
            if (referenceLogits)
                return await HashFileWithStampAsync(path, null, ct, requireFreshIdentity: true, referenceLogits: true);
        }

        string hash = await HashFileWithStampAsync(path, stamp, ct, requireFreshIdentity: referenceLogits,
            referenceLogits: referenceLogits);
        if (await ReadLinuxFileStampAsync(path, ct) != stamp)
            throw new IOException("The authoritative source changed while hashing.");
        try
        {
            await AtomicWriteAsync(receiptPath, new AuthoritativeDigestReceipt(1, path, stamp, hash), ct);
        }
        catch (Exception ex) when (referenceLogits && (ex is IOException or UnauthorizedAccessException))
        {
            PipelineTrace.Event("benchmark.reference-digest-cache-unavailable", new { reason = ex.GetType().Name });
        }
        return hash;
    }

    internal static async Task<string?> ReadLinuxFileStampAsync(string path, CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux())
            return null;
        ct.ThrowIfCancellationRequested();
        if (LinuxEvidenceFileStamp.Read(path) is { } stamp)
            return stamp;
        var start = new System.Diagnostics.ProcessStartInfo("stat")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false
        };
        foreach (string argument in new[] { "--dereference", "--format=%d:%i:%s:%y:%z", "--", path })
            start.ArgumentList.Add(argument);
        try
        {
            using var process = System.Diagnostics.Process.Start(start);
            if (process == null)
                return null;
            string result = await process.StandardOutput.ReadToEndAsync(ct);
            await process.WaitForExitAsync(ct);
            return process.ExitCode == 0 && !string.IsNullOrWhiteSpace(result) ? result.Trim() : null;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return null;
        }
    }

    internal static async Task<byte[]> HashDirectAsync(string path, long expectedLength, int? mibPerSecond, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        // Ubuntu can ship GNU dd alongside uutils releases with unaligned O_DIRECT buffers.
        string directReader = File.Exists("/usr/bin/gnudd") ? "/usr/bin/gnudd" : "dd";
        var start = new System.Diagnostics.ProcessStartInfo(directReader)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false
        };
        foreach (string argument in new[] { $"if={Path.GetFullPath(path)}", "iflag=direct", "bs=1M", "status=none" })
            start.ArgumentList.Add(argument);

        using var process = System.Diagnostics.Process.Start(start)
            ?? throw new IOException("Unable to start the direct file reader.");
        using var cancel = ct.Register(() =>
        {
            try { process.Kill(); }
            catch (InvalidOperationException) { }
            catch (System.ComponentModel.Win32Exception) { }
        });
        var stderr = process.StandardError.ReadToEndAsync(ct);
        try
        {
            var (digest, bytesRead) = await HashPacedStreamAsync(process.StandardOutput.BaseStream, mibPerSecond, ct);
            await process.WaitForExitAsync(ct);
            string diagnostics = await stderr;
            if (process.ExitCode != 0 || bytesRead != expectedLength)
                throw new IOException(
                    $"Direct file read with {directReader} failed or had unexpected length ({bytesRead} of {expectedLength} bytes). " +
                    $"{diagnostics.Trim()} Direct hashing requires a dd implementation and filesystem that support aligned direct reads.");
            return digest;
        }
        finally
        {
            if (!process.HasExited)
            {
                try { process.Kill(); }
                catch (InvalidOperationException) { }
                await process.WaitForExitAsync();
            }
        }
    }

    internal static async Task<byte[]> HashWithReadLimitAsync(Stream stream, int mibPerSecond, CancellationToken ct) =>
        (await HashPacedStreamAsync(stream, mibPerSecond, ct)).Digest;

    private static async Task<(byte[] Digest, long BytesRead)> HashPacedStreamAsync(
        Stream stream, int? mibPerSecond, CancellationToken ct)
    {
        if (mibPerSecond is int limit)
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);
        double bytesPerSecond = mibPerSecond * (1024d * 1024) ?? double.PositiveInfinity;
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        using var hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[1024 * 1024];
        int read;
        long bytesRead = 0;
        while ((read = await stream.ReadAtLeastAsync(buffer, buffer.Length, false, ct)) != 0)
        {
            bytesRead += read;
            hasher.AppendData(buffer, 0, read);
            double delaySeconds = read / bytesPerSecond - stopwatch.Elapsed.TotalSeconds;
            if (delaySeconds > 0)
                await Task.Delay(TimeSpan.FromSeconds(delaySeconds), ct);
            stopwatch.Restart();
        }
        return (hasher.GetHashAndReset(), bytesRead);
    }

    internal static string HashJson<T>(T value) => Convert.ToHexString(
        SHA256.HashData(Encoding.UTF8.GetBytes(JsonSerializer.Serialize(value)))).ToLowerInvariant();

    internal static string BindQualifiedRecipe(string recipeHash, string? payloadIdentity)
    {
        if (payloadIdentity == null)
            return recipeHash;
        if (!IsSha256(payloadIdentity))
            throw new InvalidDataException("Qualified benchmark payload identity is invalid.");
        return HashJson(new { Recipe = recipeHash, QualifiedPayload = payloadIdentity });
    }

    internal static string BindNormalizedRecipe(string recipeIdentity, string carrierCanonicalKey, string? payloadIdentity,
        string? constructionPolicyHash = null)
    {
        if (!IsSha256(recipeIdentity) || payloadIdentity == null)
            throw new InvalidDataException("Normalized recipe evidence requires the exact recipe and qualified payload identities.");
        string identity = HashJson(new { Recipe = recipeIdentity, Carrier = carrierCanonicalKey });
        if (constructionPolicyHash != null)
        {
            if (!IsSha256(constructionPolicyHash))
                throw new InvalidDataException("The normalized construction policy identity must be a SHA-256 digest.");
            identity = HashJson(new { Recipe = identity, ConstructionPolicy = constructionPolicyHash });
        }
        return BindQualifiedRecipe(identity, payloadIdentity);
    }

    internal static string? GetQualifiedRestorationIdentity(HybridQuant candidate)
    {
        if (candidate.Tensors.Count == 0)
            return null;
        if (candidate.Tensors.Count > 1)
            return HashJson(new
            {
                Carrier = candidate.BaseQuant.CanonicalKey,
                Restorations = candidate.Tensors.OrderBy(tensor => tensor.TGroup.Name, StringComparer.Ordinal)
                    .Select(tensor => new { Group = tensor.TGroup.Name, Scheme = tensor.ExactTensorScheme!.Names[0] })
                    .ToArray()
            });
        var restoration = candidate.Tensors.Single();
        return HashJson(new
        {
            Carrier = candidate.BaseQuant.CanonicalKey,
            Group = restoration.TGroup.Name,
            Scheme = restoration.ExactTensorScheme!.Names[0]
        });
    }

    public static string ComputeIdentityHash(BenchmarkEvidenceManifest manifest)
    {
        string identity = HashJson(new
        {
            manifest.SchemaVersion, manifest.RecipeHash, manifest.NativeSourceSha256,
            manifest.EvaluatorHash, manifest.ExecutionPolicyHash, manifest.ModelSha256, manifest.TokenTarget, manifest.SaveLogits, manifest.CompareLogits,
            manifest.QuantizerThreadCount, manifest.ScratchWriterCapacity, manifest.ImatrixApplied,
            manifest.AllowIndependentGpuTopology, manifest.EquivalentSourceEvidenceHash,
            Domains = manifest.Domains.OrderBy(x => x.Key, StringComparer.Ordinal).Select(x => new
            {
                Domain = x.Key, x.Value.CorpusSha256, x.Value.ReferenceDefinitionHash, x.Value.ReferenceLogitsSha256
            }).ToArray()
        });
        if (manifest.SelectedGraph != null)
            identity = HashJson(new { Evidence = identity, Graph = manifest.SelectedGraph });
        if (manifest.QualifiedPayloadIdentity != null)
            identity = HashJson(new { Evidence = identity, QualifiedPayload = manifest.QualifiedPayloadIdentity });
        if (manifest.NormalizedConstructionPolicyHash != null)
            identity = HashJson(new { Evidence = identity, NormalizedConstructionPolicy = manifest.NormalizedConstructionPolicyHash });
        return manifest.QualifiedRestorationIdentity == null ? identity
            : HashJson(new { Evidence = identity, Restoration = manifest.QualifiedRestorationIdentity });
    }

    /// <summary>Subset domains may reuse a completed superset; an output digest is checked whenever
    /// the output exists. Missing identity, changed budget or changed contents always miss.</summary>
    public static bool IsCompatible(BenchmarkEvidenceManifest? stored, BenchmarkEvidenceManifest expected) =>
        IsCompatible(stored, expected, equivalentArtifacts: null);

    internal static bool IsCompatible(BenchmarkEvidenceManifest? stored, BenchmarkEvidenceManifest expected,
        (StandaloneTensorIdentity Original, StandaloneTensorIdentity Rebuilt)? equivalentArtifacts,
        string? verifiedGraphRecipe = null)
    {
        bool matchedGraph = verifiedGraphRecipe != null && stored?.SelectedGraph?.RecipeSha256 == verifiedGraphRecipe &&
            expected.SelectedGraph == null && IsSha256(expected.ModelSha256);
        bool sameArtifact = stored?.ModelSha256 == expected.ModelSha256 || string.IsNullOrEmpty(expected.ModelSha256) ||
            equivalentArtifacts is { } pair && pair.Original.ArtifactSha256 == stored?.ModelSha256 &&
            pair.Rebuilt.ArtifactSha256 == expected.ModelSha256 && pair.Original.HasSameEffectiveContent(pair.Rebuilt);
        if (stored == null || stored.Domains == null || stored.Domains.Values.Any(x => x == null) || stored.SchemaVersion != SchemaVersion ||
            !HasValidArtifactIdentity(stored) || !IsSha256(stored.RecipeHash) ||
            (!matchedGraph && stored.SelectedGraph != expected.SelectedGraph) ||
            stored.IdentityHash != ComputeIdentityHash(stored) ||
            stored.RecipeHash != expected.RecipeHash || stored.QualifiedPayloadIdentity != expected.QualifiedPayloadIdentity ||
            stored.QualifiedRestorationIdentity != expected.QualifiedRestorationIdentity ||
            stored.NormalizedConstructionPolicyHash != expected.NormalizedConstructionPolicyHash ||
            stored.NativeSourceSha256 != expected.NativeSourceSha256 ||
            stored.EvaluatorHash != expected.EvaluatorHash || stored.TokenTarget != expected.TokenTarget ||
            stored.ExecutionPolicyHash != expected.ExecutionPolicyHash ||
            stored.SaveLogits != expected.SaveLogits ||
            stored.CompareLogits != expected.CompareLogits ||
            stored.AllowIndependentGpuTopology != expected.AllowIndependentGpuTopology ||
            (!matchedGraph && !sameArtifact))
            return false;
        return expected.Domains.All(x => stored.Domains.TryGetValue(x.Key, out var actual) &&
            actual.CorpusSha256 == x.Value.CorpusSha256 &&
            actual.ReferenceDefinitionHash == x.Value.ReferenceDefinitionHash &&
            actual.ReferenceLogitsSha256 == x.Value.ReferenceLogitsSha256);
    }

    internal static async Task<bool> BindEquivalentMeasurementAsync(BenchmarkEvidenceManifest source,
        BenchmarkEvidenceManifest target, string sourceDir, string targetDir, CancellationToken ct)
    {
        if (source.SelectedGraph == null) return TryBindEquivalentStandalone(source, target);
        if (target.SelectedGraph != null || !string.IsNullOrEmpty(target.ModelSha256) ||
            source.ImatrixApplied != target.ImatrixApplied) return false;
        var receipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(await File.ReadAllTextAsync(
            Path.Combine(sourceDir, GraphBenchmarkReceipt.FileName), ct));
        if (receipt?.Production == null) return false;
        try
        {
            if (receipt.Bind(target, "general") != source.SelectedGraph) return false;
        }
        catch (InvalidDataException) { return false; }
        // Retain the exact observation and execution route. Only the logical recipe label can change.
        string recipe = target.RecipeHash;
        target.RecipeHash = source.RecipeHash;
        target.SelectedGraph = source.SelectedGraph;
        bool compatible = IsCompatible(source, target);
        target.RecipeHash = recipe;
        if (!compatible)
        {
            target.SelectedGraph = null;
            return false;
        }
        target.EquivalentSourceEvidenceHash = source.IdentityHash;
        target.IdentityHash = ComputeIdentityHash(target);
        await AtomicWriteAsync(Path.Combine(targetDir, GraphBenchmarkReceipt.FileName), receipt, ct);
        return true;
    }

    internal static bool TryBindEquivalentStandalone(BenchmarkEvidenceManifest source, BenchmarkEvidenceManifest target)
    {
        if (source.SelectedGraph != null || target.SelectedGraph != null || source.ImatrixApplied != target.ImatrixApplied)
            return false;
        string recipe = target.RecipeHash;
        target.RecipeHash = source.RecipeHash;
        bool compatible = IsCompatible(source, target);
        target.RecipeHash = recipe;
        if (!compatible)
            return false;

        target.ModelSha256 = source.ModelSha256;
        target.EquivalentSourceEvidenceHash = source.IdentityHash;
        target.IdentityHash = ComputeIdentityHash(target);
        return true;
    }

    internal static bool HasValidArtifactIdentity(BenchmarkEvidenceManifest manifest) =>
        manifest.SelectedGraph is { } graph
            ? string.IsNullOrEmpty(manifest.ModelSha256) && manifest.CompareLogits && !manifest.SaveLogits &&
              IsSha256(graph.RecipeSha256) && IsSha256(graph.EvaluationSha256) &&
              (graph.ConstructionSha256 == null || IsSha256(graph.ConstructionSha256)) &&
              graph.ObservationId != Guid.Empty && graph.ProjectedSerializedBytes > 0
            : IsSha256(manifest.ModelSha256);

    public static bool HasValidMetrics(BenchmarkResult result, IEnumerable<string> domains, bool requireKld) =>
        result.ModelSizeBytes > 0 &&
        (result.Evidence?.SelectedGraph is not { } projected ||
         (projected.ProjectedSerializedBytes > 0 && result.ModelSizeBytes == (ulong)projected.ProjectedSerializedBytes)) &&
        result.Perplexity != null && domains.All(domain => result.Perplexity.TryGetValue(domain, out var p) && p != null &&
            double.IsFinite(p.Ppl) && p.Ppl > 0 && double.IsFinite(p.PplError) && p.PplError >= 0 &&
            (!requireKld || p.Kld is { } kld && double.IsFinite(kld) && kld >= 0));

    internal static bool HasConsistentRetainedKld(BenchmarkResult result, string directory, IEnumerable<string> domains)
    {
        // Selected graph envelopes verify the full positional observation separately.
        if (result.Evidence?.SelectedGraph != null)
            return true;
        foreach (string domain in domains)
        {
            var metric = result.Perplexity[domain];
            if (metric.Kld is not double kld || string.IsNullOrEmpty(metric.LogPath) ||
                Path.GetFileName(metric.LogPath) != metric.LogPath)
                continue;
            string log = Path.Combine(directory, metric.LogPath);
            if (!File.Exists(log))
                continue;
            string? stamp = LinuxEvidenceFileStamp.Read(log);
            if (stamp == null || !OrdinaryLogKld.TryGetValue((log, stamp), out var parsed))
            {
                parsed = BenchmarkLogParser.ParsePerplexity(log, allowMissingKld: false).Kld;
                if (stamp != null && stamp == LinuxEvidenceFileStamp.Read(log))
                    OrdinaryLogKld.TryAdd((log, stamp), parsed);
            }
            if (parsed != kld)
                return false;
        }
        return true;
    }

    public static bool RequiresComparison(HybridQuant quant, string? logitsDir, bool saveLogits)
        => !saveLogits && (quant.BaseQuant.UniqueId != BaselineQuants.NativeSourceUniqueId ||
                          quant.Tensors.Count > 0 ||
                          !string.IsNullOrWhiteSpace(logitsDir));

    public static async Task<BenchmarkResult?> TryReadCompatibleResultAsync(
        HybridQuant quant, string modelPath, string benchDir, string? klLogitsDir,
        IReadOnlyCollection<string> domains, int tokenTarget = DefaultTokenTarget,
        bool saveLogits = false, bool allowIndependentGpuTopology = true, CancellationToken ct = default,
        IReadOnlyDictionary<string, string>? corpusOverrides = null)
    {
        try
        {
            string metricsPath = Path.Combine(benchDir, "bench_metrics.json");
            if (!File.Exists(metricsPath)) return null;
            var result = JsonSerializer.Deserialize<BenchmarkResult>(await File.ReadAllTextAsync(metricsPath, ct));
            if (result?.Evidence == null || !HasValidMetrics(result, domains,
                    RequiresComparison(quant, klLogitsDir, saveLogits)) ||
                !HasConsistentRetainedKld(result, benchDir, domains)) return null;
            var expected = await CreateCoreAsync(quant, modelPath, benchDir, klLogitsDir, domains,
                tokenTarget, saveLogits, allowIndependentGpuTopology, ct, corpusOverrides, null,
                historicalReference: saveLogits ? result.Evidence : null);
            if (!IsCompatible(result.Evidence, expected)) return null;
            if (saveLogits && !await ReferencesAreCompatibleAsync(expected, klLogitsDir, ct)) return null;
            return result;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException)
        {
            return null;
        }
    }

    internal static async Task<BenchmarkResult?> TryReadCompatibleSelectedResultAsync(HybridQuant quant,
        string benchmarkDirectory, IReadOnlyCollection<string> domains, bool allowIndependentGpuTopology, CancellationToken ct)
    {
        if (!Config.Current.Source.PreferVerifiedTensorGraph ||
            BenchmarkService.CurrentExecutionPlanFingerprint().StartsWith("undiscovered", StringComparison.Ordinal) ||
            domains.Count != 1 || !domains.Contains("general", StringComparer.Ordinal))
            return null;

        try
        {
            string path = Path.Combine(benchmarkDirectory, "bench_metrics.json");
            var stored = JsonSerializer.Deserialize<BenchmarkResult>(await File.ReadAllTextAsync(path, ct));
            if (stored?.Evidence is not { SelectedGraph: not null } evidence ||
                evidence.TokenTarget != DefaultTokenTarget || evidence.AllowIndependentGpuTopology != allowIndependentGpuTopology)
                return null;
            var current = await ReadCurrentAsync(quant, evidence.IdentityHash, ct, domains);
            return current is { } result && Path.GetFullPath(result.BenchmarkDirectory) == Path.GetFullPath(benchmarkDirectory)
                ? result.Result : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    /// <summary>Gate for DB snapshots/training. The DB hash must point at an independently compatible
    /// disk envelope; nullable legacy hashes and missing artifacts never become current evidence.</summary>
    public static async Task<bool> IsCurrentAsync(HybridQuant quant, string? evidenceIdentityHash,
        CancellationToken ct = default, IReadOnlyCollection<string>? domains = null)
    {
        var current = await ReadCurrentAsync(quant, evidenceIdentityHash, ct, domains);
        if (current is not { } live) return false;
        bool required = !RecordedDiagnosticRead.Value && SourcePreservationResourceReceipt.RequiredForDiscovery;
        var receipt = required ? await SourcePreservationResourceReceipt.TryReadAsync(live.BenchmarkDirectory, live.Result, ct) : null;
        if (required && receipt == null) return false;
        if (InactiveMtp.Carrier is {} carrier && live.Result.Evidence is {SelectedGraph: {} graph} evidence &&
            evidence.EvaluatorHash == carrier.Evaluator && evidence.NativeSourceSha256 == carrier.Source)
            carrier.Recipes[evidence.IdentityHash] = graph.RecipeSha256;
        if (InactiveMtp.Current is { } mtp)
        {
            ulong size = mtp.Project(live.Result.ModelSizeBytes ?? 0, live.Result.Evidence);
            if (receipt?.GgufOverheadBytes is long overhead)
                mtp.PayloadBytes[receipt.EvidenceIdentity] = checked((long)size - overhead);
        }
        return true;
    }

    internal static async Task<(BenchmarkResult Result, string BenchmarkDirectory)?> ReadCurrentAsync(
        HybridQuant quant, string? evidenceIdentityHash, CancellationToken ct,
        IReadOnlyCollection<string>? domains = null)
    {
        if (!IsSha256(evidenceIdentityHash)) return null;
        var requestedDomains = domains ?? new[] { "general" };
        var paths = new ModelArtifactPathService();
        bool native = quant.BaseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId && quant.Tensors.Count == 0;
        string benchDir = native
            ? Path.Combine(paths.BenchDir, (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString())
            : paths.GetBenchmarkDir(QuantizationService.GetHybridName(quant));
        try
        {
            string metricsPath = Path.Combine(benchDir, "bench_metrics.json");
            if (!File.Exists(metricsPath)) return null;
            var stored = JsonSerializer.Deserialize<BenchmarkResult>(await File.ReadAllTextAsync(metricsPath, ct));
            if (stored?.Evidence is not { } recorded || recorded.IdentityHash != evidenceIdentityHash ||
                !HasValidMetrics(stored, requestedDomains, requireKld: !native) ||
                !HasConsistentRetainedKld(stored, benchDir, requestedDomains)) return null;
            // Offline queries do not need to discover hardware or recreate the old CPU
            // allocation. Live selection with a known plan requires current routing.
            var expected = await CreateCoreAsync(quant, string.Empty, benchDir, paths.GetBaseLogitsDirectory(),
                requestedDomains, DefaultTokenTarget, native, recorded.AllowIndependentGpuTopology, ct, null, recorded);
            if (recorded.SelectedGraph != null)
            {
                if (!Config.Current.Source.PreferVerifiedTensorGraph ||
                    Config.Current.Source.TensorInventoryDirectory is not string inventoryDirectory ||
                    (requestedDomains.Count != 1 || !requestedDomains.Contains("general", StringComparer.Ordinal)))
                    return null;
                string receiptPath = Path.Combine(benchDir, GraphBenchmarkReceipt.FileName);
                var receipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(await File.ReadAllTextAsync(receiptPath, ct));
                if (receipt == null || receipt.Bind(expected, "general") != recorded.SelectedGraph)
                    return null;
                if (!RecordedDiagnosticRead.Value)
                {
                    string binaryRoot = Cache.LlamaBin ?? Path.Combine(Cache.LlamaRoot!, "build", "bin");
                    string binary = Path.Combine(binaryRoot, OperatingSystem.IsWindows()
                        ? "llama-perplexity.exe" : "llama-perplexity");
                    if (await HashGraphInputAsync(ResolveCorpusPath(benchDir, "general"), ct) != receipt.Contract.CorpusSha256 ||
                        await HashReferenceLogitsAsync(Path.Combine(paths.GetBaseLogitsDirectory(), "kld_logits_general.bin"), ct)
                            != receipt.Contract.ReferenceSha256 ||
                        await ToolchainHashAtPathAsync(binary, ct, exactFileIdentity: true) != receipt.Contract.RuntimeToolchainSha256)
                        return null;
                    var hardware = Config.Current.Hardware;
                    if (hardware.BenchmarkPacedReadLibrary != null || receipt.Production != null)
                    {
                        if ((hardware.BenchmarkPacedReadLibrary != null && hardware.BenchmarkSelectedPacedReadLibrary == null) ||
                            SelectedTensorGraphBenchmark.ResolveRocmDeviceUuid(hardware) is not string deviceUuid)
                            return null;
                        var environment = new Dictionary<string, string> { ["ROCR_VISIBLE_DEVICES"] = deviceUuid };
                        var command = BenchmarkCommands.Perplexity(binary, "selected-identity.gguf",
                            ResolveCorpusPath(benchDir, "general"), true, receipt.Contract.ActualOffloadLayers, string.Empty,
                            Path.Combine(paths.GetBaseLogitsDirectory(), "kld_logits_general.bin"), compareLogits: true,
                            lazyMode: hardware.BenchmarkLazyMode, reportPlacement: true);
                        command = await BenchmarkCommands.ApplySelectedPacedLoadAsync(command, environment, hardware, ct);
                        if (SelectedTensorGraphBenchmark.IdentifyPortableSettings(command, environment) != receipt.Contract.SettingsSha256 ||
                            (receipt.Production != null && SelectedTensorGraphBenchmark.ResolveRocmPlacement(deviceUuid) != receipt.Contract.ExecutionPlacement))
                            return null;
                    }
                }
                var store = new TensorInventoryStore(Path.Combine(inventoryDirectory, "tensor-inventory.sqlite"));
                if (receipt.Production is { } production)
                {
                    // Bind checked the source digest. VerifyObservation checks the recipe against it once.
                    if (!RecordedDiagnosticRead.Value)
                    {
                        if (production.Invocation.Toolchain != await ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true))
                            return null;
                        int matrixIndex = production.Invocation.Arguments.ToList().IndexOf("--imatrix");
                        if (matrixIndex >= 0 && (matrixIndex + 1 >= production.Invocation.Arguments.Count ||
                            Cache.ActiveImatrixPath is not string activeMatrix ||
                            await HashGraphInputAsync(activeMatrix, ct) != production.Invocation.Arguments[matrixIndex + 1]))
                            return null;
                    }
                }
                else if (receipt.Composition is { } composition)
                {
                    if (Config.Current.Source.SelectedGraphClassQualificationPath is not string classPath ||
                        store.ReadRecipe(receipt.Contract.RecipeSha256) is not { } recipe)
                        return null;
                    var manifest = await SelectedGraphClassManifest.ReadAsync(classPath, ct);
                    if (manifest.Identify() != composition.ClassSha256 || !manifest.MatchesEncoder(composition.Invocation) ||
                        !manifest.Qualify(store).Admits(recipe, receipt.Contract))
                        return null;
                    if (!RecordedDiagnosticRead.Value &&
                        (Cache.ActiveImatrixPath is not string activeMatrix ||
                         await HashGraphInputAsync(activeMatrix, ct) != manifest.ImatrixSha256 ||
                         await ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true) != manifest.QuantizerToolchainSha256))
                        return null;
                }
                else
                {
                    if (Config.Current.Source.SelectedGraphQualificationPath is not string qualificationPath)
                        return null;
                    var qualifications = await SelectedGraphQualification.ReadSetAsync(qualificationPath, ct);
                    var qualification = qualifications.SingleOrDefault(item => item.Selected == receipt.Contract);
                    if (qualification == null || qualification.Construction != receipt.Construction)
                        return null;
                    qualification.Verify(store, receipt.Contract);
                }
                var observation = receipt.VerifyObservation(store, expected.NativeSourceSha256, out var observedRecipe);
                var metrics = stored.Perplexity["general"];
                if (metrics.Ppl != observation.Perplexity)
                    return null;
                if (!RecordedDiagnosticRead.Value || metrics.Kld != observation.Trace.MeanKld)
                {
                    string log = Path.Combine(inventoryDirectory, "selected-evaluations", receipt.Contract.Identify().Sha256,
                        observation.ObservationId.ToString("N") + ".log");
                    string? stamp = LinuxEvidenceFileStamp.Read(log);
                    var key = (log, stamp ?? "", observation.LogSha256, observation.ObservationId);
                    if (stamp == null || !VerifiedLogMetrics.TryGetValue(key, out var kld))
                    {
                        if (await HashGraphInputAsync(log, ct) != observation.LogSha256) return null;
                        kld = SelectedTensorGraphBenchmark.ReadOrdinaryPrecisionMetrics(log, observation.Trace).Kld;
                        if (stamp != null)
                        {
                            if (LinuxEvidenceFileStamp.Read(log) != stamp) return null;
                            VerifiedLogMetrics.TryAdd(key, kld);
                        }
                    }
                    if (metrics.Kld != kld) return null;
                }
                expected.SelectedGraph = recorded.SelectedGraph;
                if (!native && !RecordedDiagnosticRead.Value && receipt.Production is { } verifiedProduction)
                {
                    if (!IsCompatible(recorded, expected)) return null;
                    HistoricalGraphPlans.Remember(verifiedProduction, observedRecipe, receipt.Layout);
                    return (stored, benchDir);
                }
            }
            return IsCompatible(recorded, expected) &&
                   (!native || await ReferencesAreCompatibleAsync(expected, paths.GetBaseLogitsDirectory(), ct))
                ? (stored, benchDir)
                : null;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or JsonException or UnauthorizedAccessException or InvalidOperationException) { return null; }
    }

    public static Task<BenchmarkEvidenceManifest> CreateAsync(HybridQuant quant, string modelPath,
        string benchDir, string? klLogitsDir, IReadOnlyCollection<string> domains,
        int tokenTarget = DefaultTokenTarget, bool saveLogits = false,
        bool allowIndependentGpuTopology = true, CancellationToken ct = default,
        IReadOnlyDictionary<string, string>? corpusOverrides = null, string? qualifiedPayloadIdentity = null,
        string? normalizedRecipeIdentity = null)
        => CreateCoreAsync(quant, modelPath, benchDir, klLogitsDir, domains, tokenTarget,
            saveLogits, allowIndependentGpuTopology, ct, corpusOverrides, recordedPolicy: null, qualifiedPayloadIdentity, normalizedRecipeIdentity);

    internal static string? SelectRecordedExecutionPolicy(string? recorded, string plan, bool diagnostic) =>
        diagnostic || plan == "undiscovered" ? recorded : null;

    private static readonly ConcurrentDictionary<(string Live, double Ram, string Stored), string> PinnedPolicies = new();

    // The legacy policy hashed exact Linux MemTotal, but the probe stored only two
    // decimals. Recreate the original hash with each possible KiB value in that
    // rounding interval. Never substitute an unchecked recorded hash or alter live RAM.
    internal static string ResolvePinnedPolicy(SystemInfo live, double ram, string current, string stored,
        Func<SystemInfo, string> policy) => PinnedPolicies.GetOrAdd((current, ram, stored), _ =>
    {
        const int kib = 1024 * 1024;
        var historical = new SystemInfo { ThreadCount = live.ThreadCount, GpuInfo = live.GpuInfo };
        for (long n = (long)Math.Ceiling((ram - .005) * kib); n <= (ram + .005) * kib; n++)
        {
            historical.RamGb = n / (double)kib;
            if (Math.Round(historical.RamGb, 2) == ram && policy(historical) == stored) return stored;
        }
        return current;
    });

    private static async Task<BenchmarkEvidenceManifest> CreateCoreAsync(HybridQuant quant, string modelPath,
        string benchDir, string? klLogitsDir, IReadOnlyCollection<string> domains, int tokenTarget, bool saveLogits,
        bool allowIndependentGpuTopology, CancellationToken ct, IReadOnlyDictionary<string, string>? corpusOverrides,
        BenchmarkEvidenceManifest? recordedPolicy, string? qualifiedPayloadIdentity = null, string? normalizedRecipeIdentity = null,
        BenchmarkEvidenceManifest? historicalReference = null)
    {
        if (tokenTarget <= 0) throw new ArgumentOutOfRangeException(nameof(tokenTarget));
        var paths = new ModelArtifactPathService();
        string nativePath = paths.GetNativeBaseGgufPath();
        string nativeHash = await HashConfiguredAuthoritativeSourceAsync(nativePath, ct);
        string evaluatorHash = await ToolchainHashAsync("llama-perplexity", ct);
        var migration = MtpSourceMigration.For(nativeHash);
        if (migration != null && migration.Covers(recordedPolicy ?? historicalReference, evaluatorHash) &&
            (string.IsNullOrEmpty(modelPath) || Path.GetFullPath(modelPath) == Path.GetFullPath(nativePath)))
            nativeHash = migration.Previous; // reconstruct the historical comparison envelope only
        string plan = BenchmarkService.CurrentExecutionPlanFingerprint();
        string Policy(SystemInfo? hardware) => HashJson(new
        {
            Platform = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
            Architecture = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(),
            Hardware = hardware,
            GpuMemoryLimits = Cache.GpuMemoryLimitsGb.OrderBy(x => x.Key).ToArray(),
            Plan = plan
        });
        string executionPolicyHash = SelectRecordedExecutionPolicy(
            recordedPolicy?.ExecutionPolicyHash, plan, RecordedDiagnosticRead.Value) ?? Policy(Cache.SysInfo);
        string? policyHint = recordedPolicy?.ExecutionPolicyHash ?? BenchmarkService.ReferencePolicyHint;
        if (policyHint != null && policyHint != executionPolicyHash &&
            (Config.Current.Discovery.ResumeMeasuredFrontierSha256 != null || Config.Current.Discovery.ReuseCompatibleGpuPlan) &&
            BenchmarkService.PinnedPlanRam is double ram && Cache.SysInfo is { } live)
            executionPolicyHash = ResolvePinnedPolicy(live, ram, executionPolicyHash, policyHint, Policy);
        string? imatrixHash = null;
        if (Cache.IsImatrixAvailable)
            imatrixHash = recordedPolicy != null
                ? await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(ct)
                : await HashGraphInputAsync(Cache.ActiveImatrixPath ?? throw new InvalidOperationException(
                    "New measurements need --imatrix-path (actual calibration bytes); a hash-only context is read-only."), ct);
        if (Cache.IsImatrixAvailable && string.IsNullOrWhiteSpace(imatrixHash))
            throw new InvalidOperationException("Active imatrix context has no proven artifact or explicit identity.");
        // Keep the DB's imatrix identity in agreement with actual bytes, including an in-process replacement.
        Cache.ActiveImatrixIdentityHash = imatrixHash;
        bool native = quant.BaseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId;
        bool compareLogits = RequiresComparison(quant, klLogitsDir, saveLogits);
        if (saveLogits && (!native || quant.Tensors.Count > 0))
            throw new InvalidOperationException("Native reference logits must be generated from the unmodified native source.");
        int threadCount = recordedPolicy?.QuantizerThreadCount ?? (Cache.SysInfo?.ThreadCount ?? Environment.ProcessorCount);
        // Native logits read the authoritative GGUF directly. Candidate scratch
        // roots never participate in this construction. Keep the historical
        // single-writer value for compatible native receipts.
        int writerCapacity = recordedPolicy?.ScratchWriterCapacity ??
            (native && saveLogits ? 1 : Math.Max(1, Cache.ScratchRoots?.Count ?? 0));
        bool imatrixApplied = recordedPolicy != null && RecordedDiagnosticRead.Value
            ? recordedPolicy.ImatrixApplied
            : new ImatrixService().ShouldUseImatrixForQuant(quant);
        var recipe = new
        {
            NativeSource = nativeHash,
            Imatrix = imatrixHash ?? "off",
            ImatrixApplied = imatrixApplied,
            Quantizer = native && saveLogits ? "native-source" : await ToolchainHashAsync("llama-quantize", ct),
            CpuThreads = threadCount,
            ScratchWriterCapacity = writerCapacity,
            RecipeContract = QuantizationRecipeContract,
            Base = new { quant.BaseQuant.CanonicalKey, quant.BaseQuant.QuantizeBaseArgumentName,
                quant.BaseQuant.SourceRepository, quant.BaseQuant.SourceFileName },
            Groups = quant.Tensors.OrderBy(x => x.TGroup.UniqueId).Select(x => new
            {
                Group = x.TGroup.Name, Mode = x.OverrideMode.ToString(),
                Candidate = x.CandidateBaseline?.CanonicalKey,
                Exact = x.ExactTensorScheme?.Names.FirstOrDefault()
            }).ToArray(),
            Rules = TReg.All.Select(x => new { x.Name, Patterns = x.Tensors.ToArray() }).ToArray(),
            Exceptions = TReg.GetBaseQuantExceptionPatterns().ToArray(),
            Learned = qualifiedPayloadIdentity != null && !quant.BaseQuant.IsExternalRepositoryBaseline
                ? [] : await LearnedRecipeInputsAsync(quant, ct)
        };
        string recipeHash = Config.FreezeFormats.Length == 0 ? HashJson(recipe)
            : HashJson(new { Recipe = recipe, PreserveSourceFormats = Config.FreezeFormats });
        if (Config.FreezeTensorNames is { Length: > 0 } names)
            recipeHash = HashJson(new { Recipe = recipeHash, PreserveSourceTensorNames = names });
        var manifest = new BenchmarkEvidenceManifest
        {
            RecipeHash = normalizedRecipeIdentity == null
                ? BindQualifiedRecipe(recipeHash, qualifiedPayloadIdentity)
                : BindNormalizedRecipe(normalizedRecipeIdentity, quant.BaseQuant.CanonicalKey, qualifiedPayloadIdentity, recipeHash),
            NormalizedConstructionPolicyHash = normalizedRecipeIdentity == null ? null : recipeHash,
            QualifiedPayloadIdentity = qualifiedPayloadIdentity,
            QualifiedRestorationIdentity = qualifiedPayloadIdentity == null ? null : GetQualifiedRestorationIdentity(quant),
            NativeSourceSha256 = nativeHash,
            EvaluatorHash = evaluatorHash, TokenTarget = tokenTarget, SaveLogits = saveLogits,
            CompareLogits = compareLogits,
            ExecutionPolicyHash = executionPolicyHash,
            QuantizerThreadCount = threadCount, ScratchWriterCapacity = writerCapacity, ImatrixApplied = imatrixApplied,
            AllowIndependentGpuTopology = allowIndependentGpuTopology,
            ModelSha256 = string.IsNullOrWhiteSpace(modelPath) ? string.Empty :
                Path.GetFullPath(modelPath) == Path.GetFullPath(nativePath) ? nativeHash : await HashBenchmarkArtifactAsync(modelPath, ct)
        };
        if (saveLogits && !string.IsNullOrEmpty(manifest.ModelSha256) && manifest.ModelSha256 != nativeHash)
            throw new InvalidOperationException("Native reference generation was given an artifact different from the native source GGUF.");
        foreach (var domain in domains.OrderBy(x => x, StringComparer.Ordinal))
        {
            string corpus = ResolveCorpusPath(benchDir, domain, corpusOverrides);
            string corpusHash = await HashFileAsync(corpus, ct);
            var evidence = new BenchmarkDomainEvidence
            {
                CorpusSha256 = corpusHash,
                ReferenceDefinitionHash = HashJson(new { SchemaVersion, NativeSource = nativeHash,
                    Corpus = corpusHash, Evaluator = evaluatorHash, Execution = executionPolicyHash, Context = 2048, Threads = 4,
                    Policy = "llama-perplexity-stored-logits-v1" })
            };
            if (Config.Current.QualifiedRehearsal is { UseFixedSingleGpuRoute: true } rehearsal)
            {
                int contextLength = rehearsal.FixedContextLength ?? 2048;
                evidence.ReferenceDefinitionHash = HashJson(new
                {
                    Definition = evidence.ReferenceDefinitionHash, MaximumTokens = tokenTarget, Context = contextLength,
                    Batch = Math.Min(128, contextLength), Microbatch = Math.Min(64, contextLength), Parallel = 1,
                    Warmup = false, FlashAttention = "off"
                });
            }
            if (compareLogits)
            {
                if (string.IsNullOrWhiteSpace(klLogitsDir))
                    throw new InvalidOperationException("Non-native measurements require identified native reference logits.");
                var logits = await ReadCompatibleReferenceAsync(klLogitsDir, domain, evidence, ct);
                if (logits == null && migration != null && nativeHash == migration.Current &&
                    migration.Evaluator == evaluatorHash && Config.Current.QualifiedRehearsal == null)
                {
                    // New candidates use the original, unchanged reference cohort.
                    evidence.ReferenceDefinitionHash = HashJson(new { SchemaVersion, NativeSource = migration.Previous,
                        Corpus = corpusHash, Evaluator = evaluatorHash, Execution = executionPolicyHash, Context = 2048,
                        Threads = 4, Policy = "llama-perplexity-stored-logits-v1" });
                    logits = await ReadCompatibleReferenceAsync(klLogitsDir, domain, evidence, ct);
                }
                evidence.ReferenceLogitsSha256 = logits ?? throw new InvalidOperationException($"Native logits for '{domain}' have missing or incompatible evidence. Regenerate native benchmarks first.");
            }
            manifest.Domains.Add(domain, evidence);
        }
        manifest.IdentityHash = ComputeIdentityHash(manifest);
        return manifest;
    }

    internal static async Task<object[]> LearnedRecipeInputsAsync(HybridQuant quant, CancellationToken ct)
    {
        if (quant.Tensors.Count == 0 && !quant.BaseQuant.IsExternalRepositoryBaseline) return [];
        var keys = quant.Tensors.Where(x => x.CandidateBaseline != null).Select(x => x.CandidateBaseline!.CanonicalKey)
            .Append(quant.BaseQuant.CanonicalKey).Distinct(StringComparer.Ordinal).ToArray();
        await using var db = new MagicQuantContext();
        int family = TensorGroupProfileService.RequireCurrentArchitectureFamilyId();
        int profile = TensorGroupProfileService.RequireCurrentProfileId();
        var rows = await db.LearnedBaselineTensorQuants.AsNoTracking()
            .Where(x => x.ArchitectureFamilyId == family && x.TensorGroupProfileId == profile &&
                keys.Contains(x.BaselineCanonicalKey)).ToListAsync(ct);
        return rows.OrderBy(x => x.BaselineCanonicalKey, StringComparer.Ordinal).ThenBy(x => x.TensorWeightSchemeId)
            .ThenBy(x => x.TensorGroupId).ThenBy(x => x.TensorName, StringComparer.Ordinal)
            .Select(x => (object)new { x.BaselineCanonicalKey, x.TensorWeightSchemeId,
                x.TensorGroupId, x.TensorName, x.FinalQuantType }).ToArray();
    }

    public static Task<string> ToolchainHashAsync(string executable, CancellationToken ct = default,
        bool exactFileIdentity = false)
    {
        string bin = Cache.LlamaBin ?? Path.Combine(Cache.LlamaRoot ?? throw new InvalidOperationException("llama.cpp path is unset."), "build", "bin");
        string exe = Path.Combine(bin, executable + (OperatingSystem.IsWindows() ? ".exe" : ""));
        return ToolchainHashAtPathAsync(exe, ct, exactFileIdentity);
    }

    internal static async Task<string> ToolchainHashAtPathAsync(string exe, CancellationToken ct,
        bool exactFileIdentity = false)
    {
        Task<string> HashAsync(string path) => exactFileIdentity ? HashGraphInputAsync(path, ct) : HashFileAsync(path, ct);
        string bin = Path.GetDirectoryName(Path.GetFullPath(exe))!;
        var files = new SortedDictionary<string, string>(StringComparer.Ordinal)
        {
            [Path.GetFileName(exe)] = await HashAsync(exe)
        };
        foreach (string path in Directory.EnumerateFiles(bin).Where(p =>
                     Path.GetFileName(p).Contains("ggml", StringComparison.OrdinalIgnoreCase) ||
                     Path.GetFileName(p).StartsWith("libllama", StringComparison.OrdinalIgnoreCase) ||
                     Path.GetFileName(p).Equals("llama.dll", StringComparison.OrdinalIgnoreCase)))
            if (new FileInfo(path).Length > 0) files[Path.GetFileName(path)] = await HashAsync(path);
        return HashJson(files);
    }

    public static string ResolveCorpusPath(string benchDir, string domain,
        IReadOnlyDictionary<string, string>? overrides = null)
    {
        if (overrides != null)
        {
            foreach (var key in overrides.Keys)
                if (key is not ("general" or "code" or "math"))
                    throw new ArgumentException($"Unknown frozen corpus domain '{key}'.", nameof(overrides));
            if (overrides.TryGetValue(domain, out var path))
            {
                if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException($"Frozen corpus path for '{domain}' is empty.");
                return Path.GetFullPath(path);
            }
        }
        return Path.Combine(Path.GetDirectoryName(benchDir)!, "_ppl_corpora", $"ppl_corpus_{domain}.txt");
    }

    public static async Task WriteReferenceEvidenceAsync(BenchmarkEvidenceManifest manifest,
        string logitsDir, string domain, CancellationToken ct = default,
        int? offloadLayers = null, int[]? deviceIndices = null, string? completedLog = null)
    {
        var reference = new NativeReferenceEvidence
        {
            DefinitionHash = manifest.Domains[domain].ReferenceDefinitionHash,
            OffloadLayers = offloadLayers, DeviceIndices = deviceIndices,
            LogSha256 = completedLog == null ? null : await HashFileAsync(completedLog, ct),
            LogitsSha256 = await HashReferenceLogitsAsync(Path.Combine(logitsDir, $"kld_logits_{domain}.bin"), ct)
        };
        await AtomicWriteAsync(Path.Combine(logitsDir, $"kld_logits_{domain}.evidence.json"), reference, ct);
    }

    internal static async Task<bool> CanResumeReferenceDomainAsync(BenchmarkDomainEvidence expected,
        string logitsDir, string domain, string log, int layers, int[] devices, CancellationToken ct)
    {
        string evidence = Path.Combine(logitsDir, $"kld_logits_{domain}.evidence.json");
        string logits = Path.Combine(logitsDir, $"kld_logits_{domain}.bin");
        if (!File.Exists(log) || !File.Exists(evidence) || !File.Exists(logits))
            return false;

        NativeReferenceEvidence? reference;
        try { reference = JsonSerializer.Deserialize<NativeReferenceEvidence>(await File.ReadAllTextAsync(evidence, ct)); }
        catch (JsonException) { return false; }
        return reference?.DefinitionHash == expected.ReferenceDefinitionHash &&
            reference.OffloadLayers == layers && reference.DeviceIndices?.SequenceEqual(devices) == true &&
            IsSha256(reference.LogSha256) && reference.LogSha256 == await HashFileAsync(log, ct) &&
            IsSha256(reference.LogitsSha256) && reference.LogitsSha256 == await HashReferenceLogitsAsync(logits, ct);
    }

    internal static async Task<int> ReadQualifiedReferenceOffloadAsync(
        BenchmarkEvidenceManifest manifest, string logitsDir, string domain, int deviceIndex, CancellationToken ct)
    {
        string path = Path.Combine(logitsDir, $"kld_logits_{domain}.evidence.json");
        var reference = JsonSerializer.Deserialize<NativeReferenceEvidence>(await File.ReadAllTextAsync(path, ct));
        var expected = manifest.Domains[domain];
        if (reference == null || reference.DefinitionHash != expected.ReferenceDefinitionHash ||
            reference.LogitsSha256 != expected.ReferenceLogitsSha256 ||
            reference.OffloadLayers is not int layers || layers <= 0 ||
            reference.DeviceIndices is not [int referenceDevice] || referenceDevice != deviceIndex)
            throw new InvalidDataException("Qualified rehearsal requires a reference with recorded offload layers on its selected GPU.");
        return layers;
    }

    internal static async Task ValidateExecutionInputsAsync(BenchmarkEvidenceManifest started,
        HybridQuant quant, string modelPath, string benchDir, string? logitsDir,
        IReadOnlyCollection<string> domains, IReadOnlyDictionary<string, string>? corpusOverrides,
        CancellationToken ct, string? normalizedRecipeIdentity = null)
    {
        var completed = await CreateAsync(quant, modelPath, benchDir, logitsDir, domains,
            started.TokenTarget, started.SaveLogits, started.AllowIndependentGpuTopology, ct, corpusOverrides,
            started.QualifiedPayloadIdentity, normalizedRecipeIdentity);
        if (!IsCompatible(started, completed))
            throw new InvalidOperationException("Artifact or evaluation inputs changed during measurement. No current evidence was saved.");
    }

    private static async Task<string?> ReadCompatibleReferenceAsync(string logitsDir, string domain,
        BenchmarkDomainEvidence expected, CancellationToken ct)
    {
        string path = Path.Combine(logitsDir, $"kld_logits_{domain}.evidence.json");
        if (!File.Exists(path)) return null;
        var reference = JsonSerializer.Deserialize<NativeReferenceEvidence>(await File.ReadAllTextAsync(path, ct));
        if (reference?.DefinitionHash != expected.ReferenceDefinitionHash || !IsSha256(reference.LogitsSha256)) return null;
        string actual = await HashReferenceLogitsAsync(Path.Combine(logitsDir, $"kld_logits_{domain}.bin"), ct);
        return actual == reference.LogitsSha256 ? actual : null;
    }

    private static async Task<bool> ReferencesAreCompatibleAsync(BenchmarkEvidenceManifest expected,
        string? logitsDir, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(logitsDir)) return false;
        foreach (var (domain, evidence) in expected.Domains)
            if (await ReadCompatibleReferenceAsync(logitsDir, domain, evidence, ct) == null) return false;
        return true;
    }

    public static async Task ArchiveExistingMetricsAsync(string benchDir, CancellationToken ct = default,
        string? archiveRootOverride = null)
    {
        string path = Path.Combine(benchDir, "bench_metrics.json");
        if (!Directory.Exists(benchDir)) return;
        string? contents = File.Exists(path) ? await File.ReadAllTextAsync(path, ct) : null;
        var logs = Directory.GetFiles(benchDir, "perplexity_*.log");
        string logitsDir = Path.Combine(benchDir, "logits");
        var sidecars = Directory.Exists(logitsDir) ? Directory.GetFiles(logitsDir, "kld_logits_*.evidence.json") : [];
        if (contents == null && logs.Length == 0 && sidecars.Length == 0) return;
        string archive = Path.Combine(archiveRootOverride ?? Path.Combine(benchDir, "history"),
            contents == null ? "partial-" + Guid.NewGuid().ToString("N") : HashJson(contents));
        Directory.CreateDirectory(archive);
        string destination = Path.Combine(archive, "bench_metrics.json");
        if (contents != null && !File.Exists(destination)) await File.WriteAllTextAsync(destination, contents, ct);
        string archivedFootprint = Path.Combine(archive, SourcePreservationResourceReceipt.FileName);
        if (contents != null && !File.Exists(archivedFootprint) &&
            File.Exists(Path.Combine(benchDir, SourcePreservationResourceReceipt.FileName)))
        {
            BenchmarkResult? archivedMeasurement = null;
            try { archivedMeasurement = JsonSerializer.Deserialize<BenchmarkResult>(contents); }
            catch (JsonException) { /* Preserve the raw metrics above even if unreadable. */ }
            if (archivedMeasurement != null &&
                await SourcePreservationResourceReceipt.TryReadAsync(benchDir, archivedMeasurement, ct) is { } footprint)
                await AtomicWriteAsync(archivedFootprint, footprint, ct);
        }
        foreach (string log in logs.Concat(sidecars))
        {
            string archivedLog = Path.Combine(archive, Path.GetFileName(log));
            if (!File.Exists(archivedLog)) File.Copy(log, archivedLog);
        }
    }

    public static async Task ArchiveForNativeRepairAsync(string benchDir, CancellationToken ct = default)
    {
        string archiveRoot = Path.Combine(Path.GetDirectoryName(benchDir)!, "_evidence_history", "native-repair",
            Path.GetFileName(benchDir));
        await ArchiveExistingMetricsAsync(benchDir, ct, archiveRoot);
        string priorHistory = Path.Combine(benchDir, "history");
        if (Directory.Exists(priorHistory))
        {
            Directory.CreateDirectory(archiveRoot);
            Directory.Move(priorHistory, Path.Combine(archiveRoot, "prior-history-" + Guid.NewGuid().ToString("N")));
        }
    }

    internal static async Task ArchiveDbEvidenceAsync(AiBenchmark benchmark, CancellationToken ct = default)
    {
        var archived = new
        {
            SchemaVersion, Kind = "historical-database-evidence", benchmark.Id,
            benchmark.ArchitectureFamilyId, benchmark.TensorGroupProfileId, benchmark.AiModelHashId,
            benchmark.ImatrixDefinitionId, benchmark.TensorComboId, benchmark.EvidenceIdentityHash,
            benchmark.SizeBytes, benchmark.Ngl, benchmark.TokensPerSecond,
            Categories = benchmark.CategorBenchmarks.OrderBy(x => x.Category)
                .Select(x => new { x.Category, x.Kld, x.Ppl, x.PplError }).ToArray()
        };
        string path = Path.Combine(new ModelArtifactPathService().BenchDir, "_evidence_history", "database",
            benchmark.Id.ToString("N"), HashJson(archived) + ".json");
        if (!File.Exists(path)) await AtomicWriteAsync(path, archived, ct);
    }

    public static async Task AtomicWriteAsync<T>(string path, T value, CancellationToken ct = default)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            await File.WriteAllTextAsync(temp, JsonSerializer.Serialize(value, JsonOptions), ct);
            File.Move(temp, path, overwrite: true);
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    private static bool IsSha256(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);
    private sealed class NativeReferenceEvidence
    {
        public string DefinitionHash { get; set; } = string.Empty;
        public string LogitsSha256 { get; set; } = string.Empty;
        public string? LogSha256 { get; set; }
        public int? OffloadLayers { get; set; }
        public int[]? DeviceIndices { get; set; }
    }
}
