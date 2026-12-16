namespace MagicQuant.Services;

internal sealed class GgufTensorReadResult
{
    public string? Error { get; set; }
    public string? Architecture { get; set; }
    public string? MetadataSha256 { get; set; }
    public int? BlockCount { get; set; }
    public int? NextnPredictLayers { get; set; }
    public int? SplitIndex { get; set; }
    public int? SplitCount { get; set; }
    public int? SplitTensorCount { get; set; }
    public int? ImatrixChunkCount { get; set; }
    public int? ImatrixChunkSize { get; set; }
    public string? ImatrixCheckpointIdentity { get; set; }
    public bool HasUnprotectedMultidimensionalTensors { get; set; }
    public System.Text.Json.JsonElement ProtectedOptions { get; set; }
    public Dictionary<string, ProtectedTensor> ProtectedTensors { get; set; } = new(StringComparer.Ordinal);
    public List<string> TensorNames { get; set; } = new();
    public Dictionary<string, string> TensorShapes { get; set; } = new(StringComparer.Ordinal);
    public Dictionary<string, long> TensorPayloadOffsets { get; set; } = new(StringComparer.Ordinal);
    public Dictionary<string, long> TensorPayloadBytes { get; set; } = new(StringComparer.Ordinal);
    public Dictionary<string, TensorEncodingLayout> EncodingLayouts { get; set; } = new(StringComparer.Ordinal);
    public Dictionary<string, string> TensorTypes { get; set; } = new(StringComparer.Ordinal);
}

internal sealed record TensorEncodingLayout(int BlockElements, int BlockBytes);

internal sealed record ProtectedTensor(string Scheme, string Shape, long ByteCount, string Sha256);

internal sealed class ExternalBaselineTensorParityResult
{
    public required GgufTensorReadResult NativeMetadata { get; init; }
    public required GgufTensorReadResult ExternalMetadata { get; init; }
    public IReadOnlyList<string> InheritedOptionalTensorNames { get; init; } = [];
    public int OmittedNextnLayerCount { get; init; }
    public IReadOnlyList<string> InheritedProtectedCompanions { get; init; } = [];
    public IReadOnlyList<string> InheritedFixedComponents { get; init; } = [];
    public IReadOnlyList<string> IgnoredProviderCompanions { get; init; } = [];
    public IReadOnlyDictionary<string, string> ProjectedProviderTensors { get; init; } = new Dictionary<string, string>();
}

internal static class ExternalBaselineTensorParity
{
    public static ExternalBaselineTensorParityResult ValidateOrThrow(
        GgufTensorReadResult nativeMetadata,
        GgufTensorReadResult externalMetadata,
        IReadOnlyCollection<string>? independentlyFixedTensors = null)
    {
        ArgumentNullException.ThrowIfNull(nativeMetadata);
        ArgumentNullException.ThrowIfNull(externalMetadata);

        var nativeNames = nativeMetadata.TensorNames
            .OrderBy(x => x, StringComparer.Ordinal)
            .ToList();
        var externalNames = externalMetadata.TensorNames
            .OrderBy(x => x, StringComparer.Ordinal)
            .ToList();

        if (nativeNames.Distinct(StringComparer.Ordinal).Count() != nativeNames.Count ||
            externalNames.Distinct(StringComparer.Ordinal).Count() != externalNames.Count)
            throw new InvalidOperationException("Duplicate tensor names in native or external baseline directory.");

        var missing = nativeNames
            .Except(externalNames, StringComparer.Ordinal)
            .OrderBy(x => x, StringComparer.Ordinal)
            .ToList();
        var unexpected = externalNames
            .Except(nativeNames, StringComparer.Ordinal)
            .OrderBy(x => x, StringComparer.Ordinal)
            .ToList();

        var inheritedCompanions = missing.Where(name => nativeMetadata.ProtectedTensors.ContainsKey(name) &&
            IsFrozenWeightCompanion(nativeMetadata, name)).ToArray();
        var inheritedComponents = missing.Where(name => nativeMetadata.ProtectedTensors.ContainsKey(name) &&
            independentlyFixedTensors?.Contains(name, StringComparer.Ordinal) == true).ToArray();
        var ignoredCompanions = unexpected.Where(name => IsFrozenWeightCompanion(nativeMetadata, name)).ToArray();
        missing.RemoveAll(name => inheritedCompanions.Contains(name, StringComparer.Ordinal) ||
            inheritedComponents.Contains(name, StringComparer.Ordinal));
        unexpected.RemoveAll(name => ignoredCompanions.Contains(name, StringComparer.Ordinal));

        var projected = ProjectFusedTensors(nativeMetadata, externalMetadata, missing, unexpected);
        int omittedLayerCount = 0;
        if (unexpected.Count == 0 && (missing.Count == 0 ||
            TryValidateDeclaredOptionalNextnOmission(nativeMetadata, externalMetadata, missing, out omittedLayerCount)))
        {
            return new ExternalBaselineTensorParityResult
            {
                NativeMetadata = nativeMetadata,
                ExternalMetadata = externalMetadata,
                InheritedOptionalTensorNames = missing,
                OmittedNextnLayerCount = omittedLayerCount,
                InheritedProtectedCompanions = inheritedCompanions,
                InheritedFixedComponents = inheritedComponents,
                IgnoredProviderCompanions = ignoredCompanions,
                ProjectedProviderTensors = projected,
            };
        }

        throw new InvalidOperationException(
            $"External/custom baseline tensor mismatch detected. " +
            $"Missing=[{string.Join(", ", missing.Take(20))}] " +
            $"Unexpected=[{string.Join(", ", unexpected.Take(20))}]. " +
            "MagicQuant permits verified fused-to-split recipe projections, source-owned components and scale companions, and declared trailing NextN/MTP omissions; " +
            "all model-trunk tensors must exactly match the source model.");
    }

    // These are names for the same row concatenations in the Qwen4 GGUF loader.
    // Only the provider type transfers; reconstruction reads the separate authoritative weights.
    private static readonly (string Fused, string First, string Second)[] Qwen4RowConcatenations =
    [
        ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"),
        ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"),
        ("attn_qkv_gate", "attn_qkv", "attn_gate"),
        ("ssm_beta_alpha", "ssm_beta", "ssm_alpha"),
    ];

    private static Dictionary<string, string> ProjectFusedTensors(GgufTensorReadResult native,
        GgufTensorReadResult provider, List<string> missing, List<string> unexpected)
    {
        var projected = new Dictionary<string, string>(StringComparer.Ordinal);
        if (native.Architecture != "qwen4exp" || provider.Architecture != native.Architecture)
            return projected;

        var missingSet = missing.ToHashSet(StringComparer.Ordinal);
        foreach (string name in unexpected.ToArray())
        {
            if (!TryGetBlockIndex(name, out int layer))
                continue;
            foreach (var (fused, first, second) in Qwen4RowConcatenations)
            {
                if (name != $"blk.{layer}.{fused}.weight")
                    continue;
                string firstName = $"blk.{layer}.{first}.weight";
                string secondName = $"blk.{layer}.{second}.weight";
                if (!missingSet.Contains(firstName) || !missingSet.Contains(secondName) ||
                    !provider.TensorTypes.ContainsKey(name) ||
                    !TryMatrixShape(provider, name, out long columns, out long rows) ||
                    !TryMatrixShape(native, firstName, out long firstColumns, out long firstRows) ||
                    !TryMatrixShape(native, secondName, out long secondColumns, out long secondRows) ||
                    columns != firstColumns || columns != secondColumns || firstRows >= rows || secondRows != rows - firstRows)
                    continue;

                projected.Add(firstName, name);
                projected.Add(secondName, name);
                unexpected.Remove(name);
            }
        }
        missing.RemoveAll(projected.ContainsKey);
        return projected;
    }

    private static bool TryMatrixShape(GgufTensorReadResult result, string name, out long columns, out long rows)
    {
        columns = rows = 0;
        return result.TensorShapes.GetValueOrDefault(name)?.Split(',') is { Length: 2 } shape &&
               long.TryParse(shape[0], out columns) && long.TryParse(shape[1], out rows) && columns > 0 && rows > 0;
    }

    private static bool IsFrozenWeightCompanion(GgufTensorReadResult native, string name)
    {
        foreach (string suffix in new[] { ".scale", ".input_scale" })
            if (name.EndsWith(suffix, StringComparison.Ordinal))
                return native.ProtectedTensors.ContainsKey(name[..^suffix.Length] + ".weight");
        return false;
    }

    private static bool TryValidateDeclaredOptionalNextnOmission(
        GgufTensorReadResult nativeMetadata,
        GgufTensorReadResult externalMetadata,
        IReadOnlyCollection<string> missing,
        out int omittedLayerCount)
    {
        omittedLayerCount = 0;
        if (missing.Count == 0 ||
            string.IsNullOrWhiteSpace(nativeMetadata.Architecture) ||
            !string.Equals(nativeMetadata.Architecture, externalMetadata.Architecture,
                StringComparison.Ordinal) ||
            nativeMetadata.BlockCount is not > 0 ||
            externalMetadata.BlockCount is not > 0 ||
            nativeMetadata.NextnPredictLayers is not >= 0 ||
            externalMetadata.NextnPredictLayers is not >= 0)
        {
            return false;
        }

        int nativeBlockCount = nativeMetadata.BlockCount.Value;
        int externalBlockCount = externalMetadata.BlockCount.Value;
        int nativeNextnLayers = nativeMetadata.NextnPredictLayers.Value;
        int externalNextnLayers = externalMetadata.NextnPredictLayers.Value;
        int nativeTrunkBlockCount = nativeBlockCount - nativeNextnLayers;
        int externalTrunkBlockCount = externalBlockCount - externalNextnLayers;
        int omittedNextnLayers = nativeNextnLayers - externalNextnLayers;

        // Qwen GGUF block_count includes its trailing NextN layers. Therefore 65/1 and
        // 64/0 describe the same 64-block model trunk. Both the trunk size and the exact
        // block-count reduction must agree with the declared NextN reduction.
        if (omittedNextnLayers <= 0 ||
            nativeTrunkBlockCount <= 0 ||
            externalTrunkBlockCount != nativeTrunkBlockCount ||
            nativeBlockCount - externalBlockCount != omittedNextnLayers)
        {
            return false;
        }

        int firstOmittedBlock = externalBlockCount;
        int endExclusive = nativeBlockCount;

        bool IsInOmittedRange(string tensorName) =>
            TryGetBlockIndex(tensorName, out int blockIndex) &&
            blockIndex >= firstOmittedBlock &&
            blockIndex < endExclusive;

        // A file declaring fewer NextN layers must omit those layers completely. A partial
        // block is still malformed and must not be accepted as an optional-layer omission.
        if (externalMetadata.TensorNames.Any(IsInOmittedRange) || missing.Any(x => !IsInOmittedRange(x)))
            return false;

        omittedLayerCount = omittedNextnLayers;
        return true;
    }

    private static bool TryGetBlockIndex(string tensorName, out int blockIndex)
    {
        blockIndex = default;
        const string prefix = "blk.";
        if (!tensorName.StartsWith(prefix, StringComparison.Ordinal))
            return false;

        int separator = tensorName.IndexOf('.', prefix.Length);
        if (separator <= prefix.Length)
            return false;

        return int.TryParse(tensorName.AsSpan(prefix.Length, separator - prefix.Length), out blockIndex);
    }
}
