using System.Globalization;

namespace MagicQuant.Services;

/// <summary>Geometry and operator admission for the physically compared LFM3 dense encoder.
/// Admission here still requires the calibrated encoder and construction identity checks.</summary>
internal static class CalibratedDenseEncodingScope
{
    internal static bool Supports(string architecture, IndexedTensor source, string targetType)
    {
        if (architecture != "lfm3" || source.Type != "BF16" || !SupportsOperator(source.Name, targetType))
            return false;

        int blockSize = targetType switch
        {
            "F32" => 1,
            "Q8_0" => 32,
            "Q3_K" or "Q4_K" or "Q5_K" or "Q6_K" => 256,
            _ => 0
        };
        string[] shape = source.Shape.Split(',');
        return blockSize != 0 && shape.Length == 2 &&
            long.TryParse(shape[0], NumberStyles.None, CultureInfo.InvariantCulture, out long width) &&
            long.TryParse(shape[1], NumberStyles.None, CultureInfo.InvariantCulture, out long rows) &&
            width > 0 && rows > 0 && width % blockSize == 0 &&
            source.Length % 2 == 0 && source.Length / 2 / width == rows && source.Length / 2 % width == 0;
    }

    internal static long PayloadBytes(IndexedTensor source, string targetType)
    {
        var (elements, encoded) = targetType switch
        {
            "F32" => (1, 4), "Q8_0" => (32, 34), "Q3_K" => (256, 110),
            "Q4_K" => (256, 144), "Q5_K" => (256, 176), "Q6_K" => (256, 210),
            _ => throw new InvalidDataException("Unknown calibrated tensor block geometry."),
        };
        return checked(source.Length / 2 / elements * encoded);
    }

    private static bool SupportsOperator(string name, string targetType)
    {
        if (name == "token_embd.weight")
            return targetType is "Q8_0" or "Q6_K" or "Q5_K";

        if (!name.StartsWith("blk.", StringComparison.Ordinal))
            return false;
        ReadOnlySpan<char> suffix = name.AsSpan(4);
        int separator = suffix.IndexOf('.');
        if (separator < 1 || !int.TryParse(suffix[..separator], NumberStyles.None,
                CultureInfo.InvariantCulture, out _))
            return false;
        if (targetType == "F32")
            return suffix[(separator + 1)..].SequenceEqual("attn_gate.weight");

        return suffix[(separator + 1)..] switch
        {
            "attn_output.weight" or "attn_v.weight" or "ffn_down.weight" => targetType != "Q3_K",
            "attn_q.weight" or "attn_k.weight" or "attn_gate.weight" or "ffn_gate.weight" or "ffn_up.weight" or
                "shortconv.in_proj.weight" or "shortconv.out_proj.weight" => true,
            _ => false
        };
    }
}
