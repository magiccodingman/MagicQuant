using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal static class MeasuredSurvivorSpacing
{
    internal static List<BenchmarkSnapshotRecord> Apply(
        IReadOnlyList<BenchmarkSnapshotRecord> snapshots, List<BaselineEliminationRecord> eliminations,
        FinalRealBenchmarkEliminationService finalEliminator, double minimumGapFraction,
        MeasuredDiscoveryFootprints? footprints = null)
    {
        // Filter before both the small-list shortcut and the global span calculation.
        snapshots = snapshots.Where(x => !x.IsNativeReference).ToArray();
        if (snapshots.Count <= 2)
            return snapshots.ToList();

        ulong Size(BenchmarkSnapshotRecord record) => footprints?.GetOptimizationBytes(record) ?? record.SizeBytes;
        FinalRealEliminationResult Eliminate(IReadOnlyCollection<BenchmarkSnapshotRecord> records) =>
            footprints == null ? finalEliminator.Eliminate(records) : finalEliminator.Eliminate(records, footprints);

        var ordered = snapshots
            .OrderBy(Size)
            .ThenBy(x => x.Kld)
            .ToList();

        ulong minSize = ordered.Min(Size);
        ulong maxSize = ordered.Max(Size);
        ulong globalSpan = maxSize > minSize ? maxSize - minSize : 0;

        if (globalSpan == 0)
            return Eliminate(ordered).Survivors.ToList();

        ulong minGap = (ulong)Math.Round(globalSpan * minimumGapFraction, MidpointRounding.AwayFromZero);
        if (minGap == 0)
            return Eliminate(ordered).Survivors.ToList();

        var kept = new List<BenchmarkSnapshotRecord>();

        foreach (var snap in ordered)
        {
            var tooClose = kept
                .Where(x => Distance(Size(x), Size(snap)) < minGap)
                .OrderBy(x => Distance(Size(x), Size(snap)))
                .FirstOrDefault();

            if (tooClose == null)
            {
                kept.Add(snap);
                continue;
            }

            var winner = ChooseSpacingWinner(tooClose, snap, Size(tooClose), Size(snap));
            var loser = ReferenceEquals(winner, tooClose) ? snap : tooClose;

            if (!ReferenceEquals(winner, tooClose))
            {
                kept.Remove(tooClose);
                kept.Add(winner);
            }

            eliminations.Add(new BaselineEliminationRecord
            {
                Eliminated = loser,
                Eliminator = winner,
                Reason = $"meaningful spacing collapse; size gap below {minGap:N0} bytes"
            });
        }

        return Eliminate(kept).Survivors.ToList();
    }

    private static BenchmarkSnapshotRecord ChooseSpacingWinner(
        BenchmarkSnapshotRecord left, BenchmarkSnapshotRecord right, ulong leftSize, ulong rightSize)
    {
        if (leftSize <= rightSize && left.Kld + Config.SelectionMinimumKldImprovementEpsilon < right.Kld)
            return left;

        if (rightSize <= leftSize && right.Kld + Config.SelectionMinimumKldImprovementEpsilon < left.Kld)
            return right;

        return left.Kld.CompareTo(right.Kld) switch
        {
            < 0 => left,
            > 0 => right,
            _ => leftSize <= rightSize ? left : right
        };
    }

    private static ulong Distance(ulong left, ulong right) => left >= right ? left - right : right - left;
}
