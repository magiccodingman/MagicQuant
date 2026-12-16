namespace MagicQuant.Services;

/// <summary>Resolves a donor recipe against the authoritative encoded tensor layout.</summary>
internal static class SourceRelativeRecipePolicy
{
    internal enum Preservation
    {
        Mutable,
        Competitive,
        Strict,
    }

    // EncodedBytes includes the exclusive companion records owned by this representation.
    internal sealed record Representation(string Format, int? NominalBits, long EncodedBytes);

    internal sealed record Proposal(string Name, string Group, Preservation Protection,
        Representation Native, string RequestedFormat, int? RequestedNominalBits, Representation? Projected,
        string? UnavailableReason = null);

    internal sealed record Decision(string Name, Representation Effective, bool PreservesNative, string Reason);

    internal static string[] CompanionNames(GgufTensorReadResult metadata, string name)
    {
        if (!name.EndsWith(".weight", StringComparison.Ordinal))
            return [];
        string stem = name[..^".weight".Length];
        return new[] { stem + ".scale", stem + ".input_scale" }
            .Where(metadata.TensorTypes.ContainsKey).ToArray();
    }

    internal static string? NativeConversionBlocker(GgufTensorReadResult source, string name, string targetFormat)
    {
        string sourceFormat = source.TensorTypes[name];
        if (sourceFormat == targetFormat)
            return null;
        var companions = CompanionNames(source, name);
        if (companions.Length > 0 && !SupportsRetainedScaleLayout(source, name, companions))
            return "unsupported-retained-source-scale-layout";
        if (targetFormat is "NVFP4" or "MXFP4" or "F8_E4M3" or "F8_E5M2")
            return "native-reencoding-cannot-establish-destination-companions";
        if (sourceFormat is not ("F32" or "F16" or "BF16" or "MXFP4" or "NVFP4"))
            return "native-reencoding-not-verified-for-source-format";
        return null;
    }

    // GGML's dense and indexed matmul apply the weight scale independently of
    // block type. Keep it external and preserve the activation scale separately.
    private static bool SupportsRetainedScaleLayout(GgufTensorReadResult source, string name, string[] companions)
    {
        if (source.TensorTypes[name] != "NVFP4" ||
            !source.TensorShapes.TryGetValue(name, out var shape) ||
            !companions.Any(item => item.EndsWith(".scale", StringComparison.Ordinal)))
            return false;

        var dimensions = shape.Split(',');
        return dimensions.Length is 2 or 3 && companions.All(companion =>
        {
            if (source.TensorTypes[companion] != "F32" ||
                !source.TensorShapes.TryGetValue(companion, out var scaleShape))
                return false;
            if (scaleShape == "1")
                return true;
            bool activation = companion.EndsWith(".input_scale", StringComparison.Ordinal);
            return dimensions.Length == 2
                ? !activation && scaleShape == dimensions[1]
                : scaleShape == dimensions[2] || (!activation && scaleShape == dimensions[1] + "," + dimensions[2]);
        });
    }

    internal static bool CanReleaseFormatFreeze(GgufTensorReadResult source, string name, string target,
        IReadOnlySet<string> explicitlyFrozen)
    {
        if (!source.ProtectedTensors.TryGetValue(name, out var native) ||
            !source.TensorTypes.TryGetValue(name, out var type) || native.Scheme != type ||
            explicitlyFrozen.Contains(name) ||
            (name.EndsWith(".scale", StringComparison.Ordinal) &&
                source.TensorTypes.ContainsKey(name[..^".scale".Length] + ".weight")) ||
            (name.EndsWith(".input_scale", StringComparison.Ordinal) &&
                source.TensorTypes.ContainsKey(name[..^".input_scale".Length] + ".weight")))
            return false;

        if (source.ProtectedOptions.ValueKind == System.Text.Json.JsonValueKind.Object &&
            source.ProtectedOptions.EnumerateObject().Any(option => (type != "NVFP4" || option.Name != "general.tensor_extra.prec_a4") &&
                option.Value.TryGetProperty(name, out _)))
            return false;

        return NominalBits(type) is int sourceBits && NominalBits(target) is int targetBits && targetBits < sourceBits &&
               NativeConversionBlocker(source, name, target) == null &&
               ProjectEncodedBytes(source, name, target) is long projected && projected < native.ByteCount;
    }

    internal static int? NominalBits(string format) => format switch
    {
        "F32" => 32,
        "F16" or "BF16" => 16,
        "F8_E4M3" or "F8_E5M2" => 8,
        "NVFP4" or "MXFP4" => 4,
        ['Q', >= '1' and <= '8' and var digit, '_', ..] => digit - '0',
        ['I', 'Q', >= '1' and <= '8' and var digit, '_', ..] => digit - '0',
        _ => null,
    };

    internal static long? ProjectEncodedBytes(GgufTensorReadResult metadata, string tensor, string format)
    {
        if (!metadata.TensorShapes.TryGetValue(tensor, out string? shape) ||
            !metadata.EncodingLayouts.TryGetValue(format, out var layout) ||
            layout.BlockElements <= 0 || layout.BlockBytes <= 0)
            return null;

        string[] dimensions = shape.Split(',');
        if (!long.TryParse(dimensions[0], out long columns) || columns <= 0 ||
            columns % layout.BlockElements != 0)
            return null;

        long bytes = checked(columns / layout.BlockElements * layout.BlockBytes);
        foreach (string dimension in dimensions.Skip(1))
        {
            if (!long.TryParse(dimension, out long count) || count <= 0)
                return null;
            bytes = checked(bytes * count);
        }
        return bytes;
    }

    internal static IReadOnlyList<Decision> Resolve(IEnumerable<Proposal> proposals, bool competitive)
    {
        return proposals.GroupBy(proposal => proposal.Group, StringComparer.Ordinal)
            .SelectMany(group => ResolveGroup(group, competitive))
            .OrderBy(decision => decision.Name, StringComparer.Ordinal)
            .ToArray();
    }

    private static IReadOnlyList<Decision> ResolveGroup(IEnumerable<Proposal> group, bool competitive)
    {
        var changes = group.Select(proposal => (Proposal: proposal, Decision: ResolveTensor(proposal, competitive))).ToArray();
        if (changes.Sum(change => change.Decision.Effective.EncodedBytes) <=
            changes.Sum(change => change.Proposal.Native.EncodedBytes))
            return changes.Select(change => change.Decision).ToArray();

        return changes.Select(change => change.Decision.PreservesNative
            ? change.Decision
            : Keep(change.Proposal, "larger-than-native-group")).ToArray();
    }

    private static Decision ResolveTensor(Proposal proposal, bool competitive)
    {
        if (proposal.Protection == Preservation.Strict)
            return Keep(proposal, "strict-source-preservation");
        if (proposal.Protection == Preservation.Competitive && !competitive)
            return Keep(proposal, "preserved-clone");
        if (proposal.RequestedFormat == proposal.Native.Format)
            return Keep(proposal, "same-source-format");
        if (proposal.RequestedNominalBits == null)
            return Keep(proposal, "unknown-requested-precision");
        if (proposal.Protection == Preservation.Competitive &&
            proposal.Native.NominalBits is int nativeBits && proposal.RequestedNominalBits >= nativeBits)
            return Keep(proposal, "equal-or-higher-native-precision");
        if (proposal.UnavailableReason is { } reason)
            return Keep(proposal, reason);
        if (proposal.Projected is not { EncodedBytes: > 0 } projected || projected.NominalBits == null)
            return Keep(proposal, "unsupported-native-encoding");
        if (projected.Format == proposal.Native.Format)
            return Keep(proposal, "native-plan-retains-source-format");

        if (proposal.Protection == Preservation.Competitive)
        {
            if (proposal.Native.NominalBits == null || projected.NominalBits >= proposal.Native.NominalBits)
                return Keep(proposal, "equal-or-higher-native-precision");
            if (projected.EncodedBytes >= proposal.Native.EncodedBytes)
                return Keep(proposal, "representation-does-not-shrink");
        }

        return new Decision(proposal.Name, projected, false, "authoritative-reencoding");
    }

    private static Decision Keep(Proposal proposal, string reason) => new(proposal.Name, proposal.Native, true, reason);
}
