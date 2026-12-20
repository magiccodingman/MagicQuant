using System.Globalization;

namespace MagicQuant.Services;

/// <summary>Row-local formats implemented by ggml_quantize_chunk and represented directly in GGUF.</summary>
internal static class CalibratedDenseEncodingScope
{
    internal static bool Supports(IndexedTensor source, string targetType, bool allowPacked = false)
    {
        var (sourceBlock, sourceBytes) = source.Type switch
        {
            "NVFP4" => (64, 36),
            "MXFP4" => (32, 17),
            _ => Geometry(source.Type),
        };
        var (targetBlock, targetBytes) = Geometry(targetType);
        var shape = source.Shape.Split(',');
        if (sourceBlock == 0 || targetBlock == 0 || shape.Length is < 1 or > 4 || source.Length <= 0 ||
            source.Type is not ("F32" or "F16" or "BF16" or "NVFP4" or "MXFP4") ||
            !long.TryParse(shape[0], NumberStyles.None, CultureInfo.InvariantCulture, out long width) ||
            width <= 0 || width % sourceBlock != 0 || width % targetBlock != 0)
            return false;

        long remaining = source.Length;
        foreach (string dimension in shape.Skip(1))
        {
            if (!long.TryParse(dimension, NumberStyles.None, CultureInfo.InvariantCulture, out long size) ||
                size <= 0 || remaining % size != 0)
                return false;
            remaining /= size;
        }

        if (source.Type is "NVFP4" or "MXFP4" &&
            (!allowPacked || SourceRelativeRecipePolicy.NominalBits(targetType) is not < 4 ||
             width / targetBlock * targetBytes >= remaining))
            return false;

        return remaining == checked(width / sourceBlock * sourceBytes);
    }

    internal static long PayloadBytes(IndexedTensor source, string targetType)
    {
        if (!Supports(source, targetType, allowPacked: true))
            throw new InvalidDataException("The tensor geometry is incompatible with the native row encoder.");
        var (block, bytes) = Geometry(targetType);
        long elements = source.Shape.Split(',').Aggregate(1L,
            (total, dimension) => checked(total * long.Parse(dimension, CultureInfo.InvariantCulture)));
        return checked(elements / block * bytes);
    }

    // These are ggml block layouts, not model or recipe admission rules.
    // Formats whose native pipeline manages extra scale tensors are not row-local.
    private static (int Block, int Bytes) Geometry(string targetType) => targetType switch
    {
        "F32" => (1, 4),
        "F16" or "BF16" => (1, 2),
        "Q1_0" => (128, 18),
        "Q2_0" => (64, 18),
        "Q4_0" or "IQ4_NL" => (32, 18),
        "Q4_1" => (32, 20),
        "Q5_0" => (32, 22),
        "Q5_1" => (32, 24),
        "Q8_0" => (32, 34),
        "Q2_K" => (256, 84),
        "Q3_K" => (256, 110),
        "Q4_K" => (256, 144),
        "Q5_K" => (256, 176),
        "Q6_K" => (256, 210),
        "IQ1_S" => (256, 50),
        "IQ1_M" => (256, 56),
        "IQ2_XXS" => (256, 66),
        "IQ2_XS" => (256, 74),
        "IQ2_S" => (256, 82),
        "IQ3_XXS" => (256, 98),
        "IQ3_S" => (256, 110),
        "IQ4_XS" => (256, 136),
        "TQ1_0" => (256, 54),
        "TQ2_0" => (256, 66),
        _ => (0, 0),
    };
}
