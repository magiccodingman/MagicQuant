using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

/// <summary>A heuristic exclusion retained for bounded contextual testing, never a global unban.</summary>
public sealed record IsolationRescueCandidate
{
    public byte GroupId { get; init; }
    public string GroupName { get; init; } = string.Empty;
    public byte CandidateBaselineId { get; init; }
    public string CandidateName { get; init; } = string.Empty;
    public byte AnchorBaselineId { get; init; }
    public string AnchorName { get; init; } = string.Empty;
    public ulong CandidateSizeBytes { get; init; }
    public double CandidateKld { get; init; }
    public ulong AnchorSizeBytes { get; init; }
    public double AnchorKld { get; init; }
    public double? CandidatePplDeltaPercent { get; init; }
    public double? AnchorPplDeltaPercent { get; init; }
    public double? AbsolutePplDeltaRatio { get; init; }
    public string OriginalRemovalReason { get; init; } = string.Empty;
}

internal sealed record IsolationRescuePlan(
    IsolationRescueCandidate Evidence,
    BenchmarkSnapshotRecord Incumbent,
    HybridQuant Quant);

internal static class IsolationRescuePlanner
{
    public static bool IsSizeKldImprovement(
        ulong candidateSize, double candidateKld, ulong anchorSize, double anchorKld, double epsilon) =>
        candidateSize > 0 && anchorSize > 0 && double.IsFinite(candidateKld) && double.IsFinite(anchorKld) &&
        candidateKld >= 0d && anchorKld >= 0d && candidateSize <= anchorSize && candidateKld <= anchorKld &&
        (candidateSize < anchorSize || candidateKld + Math.Max(0d, epsilon) < anchorKld);

    public static IReadOnlyList<IsolationRescueCandidate> Select(
        IEnumerable<IsolationRescueCandidate> candidates, int maxPerGroup, double epsilon)
    {
        if (maxPerGroup <= 0)
            return Array.Empty<IsolationRescueCandidate>();

        return candidates
            .Where(x => x.CandidateBaselineId != x.AnchorBaselineId &&
                IsSizeKldImprovement(x.CandidateSizeBytes, x.CandidateKld, x.AnchorSizeBytes, x.AnchorKld, epsilon))
            .DistinctBy(x => (x.GroupId, x.CandidateBaselineId))
            .GroupBy(x => x.GroupId)
            .SelectMany(g => g.OrderByDescending(x => x.AnchorKld - x.CandidateKld)
                .ThenBy(x => x.CandidateSizeBytes).ThenBy(x => x.CandidateBaselineId)
                .Take(Math.Clamp(maxPerGroup, 0, 16)))
            .OrderByDescending(x => x.AnchorKld - x.CandidateKld)
            .ThenBy(x => x.GroupId).ThenBy(x => x.CandidateBaselineId)
            .ToList();
    }

    public static IReadOnlyList<IsolationRescuePlan> BuildPlans(
        IReadOnlyList<IsolationRescueCandidate> candidates,
        IReadOnlyList<BenchmarkSnapshotRecord> incumbents,
        int maxProbes,
        IReadOnlyList<TensorGroup> activeGroups)
    {
        if (maxProbes <= 0 || candidates.Count == 0 || incumbents.Count == 0)
            return Array.Empty<IsolationRescuePlan>();

        // Visit low, high, then intermediate byte budgets. Do not adapt this order
        // to outcomes within the batch or let one incumbent consume the whole cap.
        var ordered = incumbents.DistinctBy(x => TensorConfigIdentity.ToKey(x.Config))
            .OrderBy(x => x.SizeBytes).ThenBy(x => x.Kld).ToList();
        var contextOrder = new List<BenchmarkSnapshotRecord> { ordered[0] };
        if (ordered.Count > 1) contextOrder.Add(ordered[^1]);
        if (ordered.Count > 2) contextOrder.Add(ordered[ordered.Count / 2]);
        contextOrder.AddRange(ordered);

        var seen = incumbents.Select(x => TensorConfigIdentity.ToKey(x.Config)).ToHashSet(StringComparer.Ordinal);
        var plans = new List<IsolationRescuePlan>();
        foreach (var candidate in candidates)
        {
            foreach (var incumbent in contextOrder.DistinctBy(x => TensorConfigIdentity.ToKey(x.Config)))
            {
                var effective = RankSafeKldPredictionService.EnumerateEffectiveBaselines(incumbent.Config, activeGroups)
                    .ToDictionary(x => x.Group.UniqueId, x => x.EffectiveBaselineId);
                var group = activeGroups.FirstOrDefault(x => x.UniqueId == candidate.GroupId);
                // Test the specific isolated comparison in a real surrounding context.
                // Do not extrapolate it into an arbitrary different group state.
                if (group == null || !effective.TryGetValue(group.UniqueId, out byte currentId) ||
                    currentId != candidate.AnchorBaselineId)
                    continue;

                var quant = new HybridQuant(incumbent.Config);
                quant.SetLearnedCandidateOverride(group, BaselineQuants.FromId(candidate.CandidateBaselineId));
                if (!seen.Add(TensorConfigIdentity.ToKey((TensorConfig)quant)))
                    continue;

                plans.Add(new IsolationRescuePlan(candidate, incumbent, quant));
                if (plans.Count >= Math.Clamp(maxProbes, 0, 128))
                    return plans;
            }
        }
        return plans;
    }
}
