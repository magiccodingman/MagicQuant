using MagicQuant.Models;

namespace MagicQuant.Services;

/// <summary>
/// The same deterministic requirement is applied by the SQL query before LIMIT
/// and by selection diagnostics. It uses prediction-space anchors only.
/// </summary>
internal readonly record struct NearAnchorGainRequirement(
    ulong SmallAnchorSize,
    ulong Span,
    double ZoneFraction,
    double RequiredGain)
{
    public static NearAnchorGainRequirement Create(PredictedAnchorRow smaller, PredictedAnchorRow larger) => new(
        smaller.PredictedSizeBytes,
        larger.PredictedSizeBytes > smaller.PredictedSizeBytes
            ? larger.PredictedSizeBytes - smaller.PredictedSizeBytes : 0,
        Config.SelectionNearLowerAnchorBrutalZoneFractionOfPairSpan,
        Math.Max(Config.SelectionMinimumKldImprovementEpsilon,
            Math.Abs(smaller.PredictedKld - larger.PredictedKld) * Config.SelectionNearAnchorRequiredKldGainFractionOfPairGap));

    public double FractionFromSmallAnchor(ulong candidateSize) => Span == 0
        ? 1d
        : (candidateSize > SmallAnchorSize ? candidateSize - SmallAnchorSize : 0) / (double)Span;

    public bool Passes(ulong candidateSize, double gain) =>
        Span == 0 || FractionFromSmallAnchor(candidateSize) > ZoneFraction || gain >= RequiredGain;

    // DECIMAL subtraction retains the exact unsigned byte distance before its
    // conversion to DOUBLE, matching the in-memory unsigned subtraction.
    public const string SqlPredicate = """
        (? OR
         CAST(GREATEST(CAST(PredictedSizeBytes AS DECIMAL(20,0)) - CAST(? AS DECIMAL(20,0)), 0) AS DOUBLE)
             / CAST(? AS DOUBLE) > ?
         OR Gain >= ?)
        """;

    public object[] SqlParameters => [Span == 0, SmallAnchorSize, Math.Max(Span, 1UL), ZoneFraction, RequiredGain];
}

internal static class InteriorWindowPlanner
{
    public static ulong End(
        ulong low,
        ulong high,
        ulong cursor,
        double fraction,
        bool lastWindow,
        bool completeCoverage)
    {
        if (high <= low || cursor >= high || fraction <= 0d || !double.IsFinite(fraction))
            return Math.Min(cursor, high);
        if (completeCoverage && lastWindow)
            return high;

        ulong width = (ulong)Math.Round((high - low) * Math.Clamp(fraction, 0d, 1d), MidpointRounding.AwayFromZero);
        return cursor + Math.Min(width, high - cursor);
    }
}
