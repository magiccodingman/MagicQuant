using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record RestorationSwap(TensorGroup Group, BaselineQuants Donor);

internal sealed record RestorationRegion(
    BenchmarkSnapshotRecord Incumbent,
    BenchmarkSnapshotRecord Ceiling,
    IReadOnlyList<RestorationSwap> Swaps)
{
    public HybridQuant Apply(params RestorationSwap[] swaps)
    {
        var quant = new HybridQuant(Incumbent.Config);
        foreach (var swap in swaps)
            quant.SetGroupCandidate(swap.Group, swap.Donor);
        return quant;
    }
}

internal static class AdaptiveRestorationPlanner
{
    public static RestorationRegion? Select(
        IReadOnlyList<BenchmarkSnapshotRecord> snapshots,
        IReadOnlyList<TensorGroup> groups)
    {
        var frontier = MeasuredFrontierArchive.Frontier(snapshots)
            .OrderBy(x => x.SizeBytes).ThenBy(x => x.Kld).ToArray();

        var regions = new List<RestorationRegion>();
        for (int i = 0; i + 1 < frontier.Length; i++)
        {
            var incumbent = frontier[i];
            var ceiling = frontier[i + 1];
            var carrier = BaselineQuants.FromId(incumbent.Config.BaseQuant);
            if (carrier.BitRange is < 1 or > 4 || incumbent.IsExternalPureBaseline ||
                ceiling.SizeBytes <= incumbent.SizeBytes ||
                ceiling.Kld >= incumbent.Kld)
                continue;

            var before = RankSafeKldPredictionService.EnumerateEffectiveBaselines(incumbent.Config, groups)
                .ToDictionary(x => x.Group.UniqueId, x => x.EffectiveBaselineId);
            var swaps = RankSafeKldPredictionService.EnumerateEffectiveBaselines(ceiling.Config, groups)
                .Where(x => before[x.Group.UniqueId] != x.EffectiveBaselineId)
                .Select(x => new RestorationSwap(x.Group, BaselineQuants.FromId(x.EffectiveBaselineId)))
                .Where(x => x.Donor.UniqueId == BaselineQuants.OriginalGroupId
                    ? MagicQuant.Helpers.OriginalGroups.Enabled(x.Group)
                    : !x.Donor.IsHighPrecisionExactAlias && x.Donor.BitRange > 0 &&
                      x.Donor.UniqueId != BaselineQuants.NativeSourceUniqueId)
                .OrderBy(x => Math.Abs(x.Donor.BitRange - carrier.BitRange))
                .ThenBy(x => x.Group.UniqueId).ToArray();
            if (swaps.Length > 0)
                regions.Add(new RestorationRegion(incumbent, ceiling, swaps));
        }

        return regions.OrderByDescending(x => (x.Incumbent.Kld - x.Ceiling.Kld) /
            (x.Ceiling.SizeBytes - x.Incumbent.SizeBytes)).FirstOrDefault();
    }
}
