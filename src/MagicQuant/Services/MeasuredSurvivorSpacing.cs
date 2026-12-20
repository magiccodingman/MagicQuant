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
        ulong Size(BenchmarkSnapshotRecord record) => footprints?.GetOptimizationBytes(record) ?? record.SizeBytes;
        var ordered = FrontierCuration.Pareto(snapshots, Size, r => r.Kld, r => r.CandidateIdentity);
        return FrontierCuration.Compact(ordered, Size, minimumGapFraction, (row, anchor) =>
            eliminations.Add(new BaselineEliminationRecord
            {
                Eliminated = row, Eliminator = anchor, Reason = "meaningful spacing collapse; fixed budget anchor"
            }));
    }
}
