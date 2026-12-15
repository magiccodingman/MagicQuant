using System.Globalization;

namespace MagicQuant.Services;

/// <summary>Geometry and operator admission for the calibrated dense and expert pack encoder.
/// Admission here still requires the calibrated encoder and construction identity checks.</summary>
internal static class CalibratedDenseEncodingScope
{
    internal static bool Supports(string architecture, IndexedTensor source, string targetType,
        bool hasWitnessedPayload = false)
    {
        if (source.Type != "BF16")
            return false;

        string[] shape = source.Shape.Split(',');
        long experts = 1;
        bool supported = architecture switch
        {
            "lfm3" => shape.Length == 2 && SupportsOperator(source.Name, targetType),
            "qwen4exp" => targetType is "Q8_0" or "Q6_K" && (
                shape.Length == 3 && TryReadDimension(shape[2], out experts) && experts == 256 && IsExpertWeight(source.Name) ||
                shape.Length == 2 && (hasWitnessedPayload || IsQualifiedQwenDenseWeight(source) ||
                    targetType == "Q8_0" && (source.Name, source.Shape) is
                        ("token_embd.weight" or "output.weight", "2048,248320"))),
            _ => false
        };
        int blockSize = targetType switch
        {
            "F32" => 1,
            "Q8_0" => 32,
            "Q3_K" or "Q4_K" or "Q5_K" or "Q6_K" => 256,
            _ => 0
        };
        return supported && blockSize > 0 &&
            TryReadDimension(shape[0], out long width) && TryReadDimension(shape[1], out long rows) &&
            width % blockSize == 0 && source.Length > 0 && source.Length % 2 == 0 &&
            source.Length / 2 % width == 0 && source.Length / 2 / width % rows == 0 &&
            source.Length / 2 / width / rows == experts;
    }

    private static bool TryReadDimension(string value, out long size) =>
        long.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out size) && size > 0;

    private static bool IsExpertWeight(string name)
    {
        var parts = name.Split('.');
        return parts is ["blk", _, "ffn_gate_exps" or "ffn_up_exps" or "ffn_down_exps", "weight"] &&
            int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out _);
    }

    // Limit this entry to the exact named/shape witnesses in the revised Qwen4
    // native Q8_0/Q6_K parity panel. Production class admission is separate.
    private static bool IsQualifiedQwenDenseWeight(IndexedTensor source) =>
        (source.Name, source.Shape) is
        ("output_hc_down.weight", "8192,256") or
        ("output_hc_up.weight", "256,8192") or
        ("blk.0.attn_qkv_gate.weight", "2048,12288") or
        ("blk.0.ffn_down_shexp.weight", "512,2048") or
        ("blk.0.ffn_gate_shexp.weight", "2048,512") or
        ("blk.0.ffn_up_shexp.weight", "2048,512") or
        ("blk.0.hc_attn_down_inject.weight", "8192,260") or
        ("blk.0.hc_attn_up.weight", "256,8192") or
        ("blk.0.hc_ffn_down_inject.weight", "8192,260") or
        ("blk.0.hc_ffn_up.weight", "256,8192") or
        ("blk.0.ssm_beta_alpha.weight", "2048,64") or
        ("blk.0.ssm_out.weight", "4096,2048") or
        ("blk.1.ple_key.weight", "2048,8192") or
        ("blk.1.ple_value.weight", "2048,2048") or
        ("blk.3.attn_k.weight", "2048,512") or
        ("blk.3.attn_output.weight", "4096,2048") or
        ("blk.3.attn_q.weight", "2048,8192") or
        ("blk.3.attn_v.weight", "2048,512") or
        ("blk.40.nextn.eh_proj.weight", "4096,2048") or
        ("blk.40.nextn.hc_head_down.weight", "8192,256") or
        ("blk.40.nextn.hc_head_up.weight", "256,8192");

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
