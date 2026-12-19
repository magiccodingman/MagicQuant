namespace MagicQuant.Services;

/// <summary>Serialized resource accounting. Runtime placement and VRAM need a separate measurement.</summary>
internal sealed record ModelResourceFootprint
{
    public long SerializedBytes { get; }
    public long ExcludedComponentBytes { get; }
    public long OptimizationBytes => SerializedBytes - ExcludedComponentBytes;
    public long? NonComponentTensorPayloadBytes { get; }
    public long? SerializedOverheadBytes { get; }

    private ModelResourceFootprint(long serializedBytes, long excludedComponentBytes, long? tensorPayloadBytes)
    {
        SerializedBytes = serializedBytes;
        ExcludedComponentBytes = excludedComponentBytes;
        NonComponentTensorPayloadBytes = tensorPayloadBytes - excludedComponentBytes;
        SerializedOverheadBytes = serializedBytes - tensorPayloadBytes;
    }

    internal static ModelResourceFootprint? Restore(MeasuredExportProof proof)
    {
        if (proof.Excluded is not long excluded) return null;
        if (excluded < 0 || excluded >= proof.Bytes || proof.Other < 0 || proof.Other > proof.Bytes - excluded)
            throw new InvalidDataException("Invalid persisted export footprint.");
        return new(proof.Bytes, excluded, proof.Other + excluded);
    }

    public static ModelResourceFootprint Measure(
        long serializedBytes,
        GgufTensorReadResult metadata,
        IReadOnlyDictionary<string, ProtectedTensor> excludedTensors)
    {
        long excludedBytes = 0;
        foreach (var (name, expected) in excludedTensors)
        {
            if (expected.ByteCount <= 0 ||
                expected.Sha256.Length != 64 ||
                !expected.Sha256.All(Uri.IsHexDigit) ||
                !metadata.ProtectedTensors.TryGetValue(name, out var actual) ||
                actual != expected ||
                !metadata.TensorPayloadBytes.TryGetValue(name, out long length) ||
                length != expected.ByteCount)
            {
                throw new InvalidDataException($"Cannot account for excluded tensor '{name}' without matching payload evidence.");
            }

            excludedBytes = checked(excludedBytes + length);
        }

        return FromInventory(serializedBytes, metadata, excludedBytes);
    }

    internal static ModelResourceFootprint MeasureRecipe(TensorRecipeLayout layout, TensorRecipe recipe,
        IReadOnlyDictionary<string, ProtectedTensor> excludedTensors)
    {
        var entries = recipe.Entries.ToDictionary(entry => entry.TensorName, StringComparer.Ordinal);
        if (entries.Values.Any(entry => entry.Length <= 0) ||
            layout.TensorPayloadBytes != entries.Values.Sum(entry => entry.Length) ||
            layout.SerializedBytes <= layout.TensorPayloadBytes)
            throw new InvalidDataException("Invalid serialized recipe layout.");

        long excludedBytes = 0;
        foreach (var (name, expected) in excludedTensors)
        {
            if (!entries.TryGetValue(name, out var entry) || entry.Length != expected.ByteCount ||
                entry.Type != expected.Scheme || entry.Shape != expected.Shape ||
                !string.Equals(entry.PayloadSha256, expected.Sha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Recipe does not preserve excluded tensor '{name}'.");
            excludedBytes = checked(excludedBytes + entry.Length);
        }

        return new ModelResourceFootprint(layout.SerializedBytes, excludedBytes, layout.TensorPayloadBytes);
    }

    internal static ModelResourceFootprint MeasureAuthoritativeComponent(
        long serializedBytes, GgufTensorReadResult source, IReadOnlyCollection<string> exactNames)
    {
        // The reference itself is the identity-verified source. A separate payload
        // fingerprint is needed only when proving preservation in another artifact.
        long bytes = ResolveExactSourceComponent(source, exactNames).Values.Sum(tensor => tensor.ByteCount);
        return FromInventory(serializedBytes, source, bytes);
    }

    internal static IReadOnlyDictionary<string, ProtectedTensor> ResolveExactSourceComponent(
        GgufTensorReadResult source, IReadOnlyCollection<string> exactNames)
    {
        return ExpandComponentNames(exactNames, source.ProtectedTensors.ContainsKey)
            .ToDictionary(name => name, name => source.ProtectedTensors[name], StringComparer.Ordinal);
    }

    internal static HashSet<string> ExpandComponentNames(IEnumerable<string> exactNames, Func<string,bool> present)
    {
        var component = new HashSet<string>(StringComparer.Ordinal);
        foreach (var name in exactNames)
        {
            component.Add(name);
            string prefix = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^7] : name;
            foreach (string suffix in new[] { ".scale", ".input_scale" })
                if (present(prefix + suffix)) component.Add(prefix + suffix);
        }
        return component;
    }

    private static ModelResourceFootprint FromInventory(
        long serializedBytes, GgufTensorReadResult metadata, long excludedBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(serializedBytes);
        long? tensorPayloadBytes = null;
        if (metadata.TensorNames.Count > 0 &&
            metadata.TensorNames.Count == metadata.TensorPayloadBytes.Count &&
            metadata.TensorNames.ToHashSet(StringComparer.Ordinal).SetEquals(metadata.TensorPayloadBytes.Keys))
        {
            if (metadata.TensorPayloadBytes.Values.Any(length => length <= 0))
                throw new InvalidDataException("Tensor payload inventory includes nonpositive lengths.");
            tensorPayloadBytes = metadata.TensorPayloadBytes.Values.Sum();
            if (tensorPayloadBytes > serializedBytes)
                throw new InvalidDataException("Tensor payload inventory exceeds the serialized artifact.");
        }

        if (excludedBytes >= serializedBytes)
            throw new InvalidDataException("Excluded tensor payloads must occupy less than the serialized artifact.");

        return new ModelResourceFootprint(serializedBytes, excludedBytes, tensorPayloadBytes);
    }
}

/// <summary>Serialized source-preservation facts retained independently of numerical evidence.</summary>
internal sealed record SourcePreservationResourceReceipt(
    int SchemaVersion, string EvidenceIdentity, string ArtifactSha256, long SerializedBytes,
    long PreservedComponentBytes, long? OtherTensorPayloadBytes, long? GgufOverheadBytes,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    string? GraphRecipeSha256 = null,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    string[]? ExactComponentNames = null)
{
    internal const string FileName = "source-preservation-resource.json";

    internal static bool RequiredForDiscovery =>
        Config.Current.RequiresVerifiedComponentFootprints;

    internal static SourcePreservationResourceReceipt FromMeasurement(
        MQ.DB.Models.BenchmarkResult benchmark, ModelResourceFootprint footprint)
    {
        var evidence = benchmark.Evidence ?? throw new InvalidDataException("The preserved artifact lacks benchmark evidence.");
        var receipt = new SourcePreservationResourceReceipt(evidence.SelectedGraph == null ? 1 : 2,
            evidence.IdentityHash, evidence.ModelSha256, footprint.SerializedBytes, footprint.ExcludedComponentBytes,
            footprint.NonComponentTensorPayloadBytes, footprint.SerializedOverheadBytes, evidence.SelectedGraph?.RecipeSha256,
            Config.Current.Discovery.ExactSourceComponentTensorNames == null ? null : Config.ExactSourceComponentTensorNames);
        if (!receipt.Matches(benchmark))
            throw new InvalidDataException("The preserved artifact footprint does not match its benchmark.");
        return receipt;
    }

    internal static SourcePreservationResourceReceipt FromAuthoritativeMeasurement(
        MQ.DB.Models.BenchmarkResult benchmark, ModelResourceFootprint footprint)
    {
        if (benchmark.Evidence is not { SaveLogits: true } evidence || evidence.ModelSha256 != evidence.NativeSourceSha256)
            throw new InvalidDataException("The authoritative footprint requires an unmodified native reference measurement.");
        return FromMeasurement(benchmark, footprint);
    }

    internal static async Task<SourcePreservationResourceReceipt?> TryReadAsync(
        string benchmarkDirectory, MQ.DB.Models.BenchmarkResult benchmark, CancellationToken ct)
    {
        try
        {
            string path = Path.Combine(benchmarkDirectory, FileName);
            if (!File.Exists(path))
                return null;
            var receipt = System.Text.Json.JsonSerializer.Deserialize<SourcePreservationResourceReceipt>(
                await File.ReadAllTextAsync(path, ct));
            return receipt?.Matches(benchmark) == true && receipt.MatchesConfiguredComponent() ? receipt : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            return null;
        }
    }

    private bool MatchesConfiguredComponent() => ExactComponentNames == null
        ? Config.Current.Discovery.ExactSourceComponentTensorNames == null
        : ExactComponentNames.SequenceEqual(Config.ExactSourceComponentTensorNames, StringComparer.Ordinal);

    internal static async Task<SourcePreservationResourceReceipt> VerifySnapshotAsync(
        MagicQuant.Models.BenchmarkSnapshotRecord snapshot, ulong excludedBytes, CancellationToken ct)
    {
        var paths = new ModelArtifactPathService();
        bool native = snapshot.Quant.BaseQuant.UniqueId == MQ.DB.Models.BaselineQuants.NativeSourceUniqueId &&
                      snapshot.Quant.Tensors.Count == 0;
        string directory = native
            ? Path.Combine(paths.BenchDir, (MQ.DB.Cache.TorchType ?? MQ.DB.Cache.MainTorchType.BF16).ToString())
            : paths.GetBenchmarkDir(QuantizationService.GetHybridName(snapshot.Quant));
        string metricsPath = Path.Combine(directory, "bench_metrics.json");
        var result = System.Text.Json.JsonSerializer.Deserialize<MQ.DB.Models.BenchmarkResult>(
            await File.ReadAllTextAsync(metricsPath, ct));
        if (result?.Evidence is not { } evidence || evidence.IdentityHash != snapshot.EvidenceIdentityHash)
            throw new InvalidDataException($"The retained benchmark changed for '{snapshot.DisplayName}'.");
        var receipt = await TryReadAsync(directory, result, ct);
        if (InactiveMtp.Projected(result.ModelSizeBytes ?? 0, snapshot.EvidenceIdentityHash) != snapshot.SizeBytes)
            throw new InvalidDataException("Snapshot footprint changed.");
        _ = IsolationOptimizationService.ResolveVerifiedDecisionBytes(result.ModelSizeBytes ?? 0, excludedBytes, receipt);
        return receipt ?? throw new InvalidDataException($"No verified footprint for '{snapshot.DisplayName}'.");
    }

    internal SourcePreservationResourceReceipt ForEquivalentMeasurement(
        MQ.DB.Models.BenchmarkResult source, MQ.DB.Models.BenchmarkResult equivalent)
    {
        if (!Matches(source) || equivalent.Evidence?.EquivalentSourceEvidenceHash != EvidenceIdentity)
            throw new InvalidDataException("The equivalent benchmark does not identify the preserved source measurement.");
        var rebound = this with { EvidenceIdentity = equivalent.Evidence.IdentityHash };
        if (!rebound.Matches(equivalent))
            throw new InvalidDataException("An equivalent benchmark cannot change the measured preserved artifact or footprint.");
        return rebound;
    }

    internal bool Matches(MQ.DB.Models.BenchmarkResult benchmark) =>
        benchmark.Evidence is { } evidence && EvidenceIdentity == evidence.IdentityHash &&
        EvidenceIdentity == BenchmarkEvidenceService.ComputeIdentityHash(evidence) &&
        BenchmarkEvidenceService.HasValidArtifactIdentity(evidence) &&
        (SchemaVersion == 1 && GraphRecipeSha256 == null && evidence.SelectedGraph == null &&
            ArtifactSha256 == evidence.ModelSha256 ||
         SchemaVersion == 2 && string.IsNullOrEmpty(ArtifactSha256) && evidence.SelectedGraph is { } graph &&
            GraphRecipeSha256 == graph.RecipeSha256 && graph.ProjectedSerializedBytes == SerializedBytes) &&
        SerializedBytes > 0 &&
        benchmark.ModelSizeBytes == (ulong)SerializedBytes &&
        PreservedComponentBytes > 0 && PreservedComponentBytes < SerializedBytes &&
        ((OtherTensorPayloadBytes == null && GgufOverheadBytes == null) ||
         (OtherTensorPayloadBytes is long other && other >= 0 && other <= SerializedBytes - PreservedComponentBytes &&
          GgufOverheadBytes == SerializedBytes - PreservedComponentBytes - other));
}
