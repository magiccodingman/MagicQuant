using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record IsolationOpportunity(bool[] Keep, string Reason)
{
    // Compare the same carrier across independent one-group interventions. Use
    // payload lengths for local ratios and full decision bytes for actual fit.
    internal static IsolationOpportunity Assess(TensorGroup group, ulong carrier, TensorRecipe? anchor,
        IReadOnlyList<(ulong Bytes, TensorRecipe? Map)> choices, IReadOnlyCollection<string> protectedNames,
        double threshold)
    {
        var frozen = protectedNames.ToHashSet(StringComparer.Ordinal);
        var entries = anchor?.Entries.ToDictionary(x => x.TensorName);
        var mutable = new HashSet<string>(StringComparer.Ordinal);
        var changes = new List<(long Saved, bool Conditional)?>();
        var keep = new bool[choices.Count];
        double bestWhole = 0, bestLocal = 0;
        bool unknown = false;
        int preserved = 0;
        var members = entries?.Keys.Where(n => !InactiveMtp.Contains(n) && TReg.FindMatchingGroups(n).Contains(group))
            .ToHashSet(StringComparer.Ordinal) ?? [];
        foreach (var name in members.Where(n => n.EndsWith(".weight", StringComparison.Ordinal)).ToArray())
            foreach (var suffix in new[] { ".scale", ".input_scale" })
                members.Add(name[..^7] + suffix);

        foreach (var (bytes, map) in choices)
        {
            if (entries == null || map == null || map.PrimarySourceSha256 != anchor!.PrimarySourceSha256)
            {
                changes.Add(null);
                continue;
            }

            var after = map.Entries.ToDictionary(x => x.TensorName);
            long saved = 0;
            bool conditional = false;
            foreach (var name in members)
            {
                entries.TryGetValue(name, out var before);
                after.TryGetValue(name, out var next);
                if (before?.PayloadSha256 == next?.PayloadSha256 && before?.Type == next?.Type &&
                    before?.Shape == next?.Shape && before?.Length == next?.Length) continue;
                mutable.Add(name);
                conditional |= frozen.Contains(name);
                saved += (before?.Length ?? 0) - (next?.Length ?? 0);
            }
            changes.Add((saved, conditional));
        }

        // Only count release-eligible protected bytes when that route actually
        // changes them. Strictly preserved families never enter the changed set.
        long ordinary = 0, conditionalBytes = 0;
        foreach (var name in mutable)
        {
            if (entries!.TryGetValue(name, out var entry))
            {
                if (frozen.Contains(name)) conditionalBytes += entry.Length;
                else ordinary += entry.Length;
            }
        }
        for (int i = 0; i < choices.Count; i++)
        {
            if (choices[i].Bytes >= carrier) continue;
            if (changes[i] is not { } change)
            {
                // Standalone evidence cannot prove a group-local veto.
                unknown = keep[i] = true;
                continue;
            }
            if (change.Saved <= 0) continue;
            keep[i] = true;
            if (!change.Conditional) preserved++;
            bestWhole = Math.Max(bestWhole, IsolationOptimizationService.SizeReductionRatio(carrier, choices[i].Bytes));
            var denominator = ordinary + (change.Conditional ? conditionalBytes : 0);
            if (denominator > 0) bestLocal = Math.Max(bestLocal, change.Saved / (double)denominator);
        }
        if (!unknown && Math.Max(bestWhole, bestLocal) < threshold) Array.Fill(keep, false);
        return new(keep, $"effective savings kept {keep.Count(x => x)}/{choices.Count}, carrier={carrier} B, " +
            $"mutable={ordinary} B, conditional={conditionalBytes} B, preserved saving donors={preserved}, best whole={bestWhole:P3}, " +
            $"best local={bestLocal:P3}, threshold={threshold:P2}, incomplete map={unknown}. " +
            "Exclude non-saving or padded maps and groups below both thresholds.");
    }
}
