namespace MagicQuant.Services;

internal static class FrontierCuration
{
    // A single ordered sweep, independent of spacing and presentation.
    internal static T[] Pareto<T>(IEnumerable<T> rows, Func<T, ulong> bytes, Func<T,double> loss, Func<T,string> key)
    {
        double best = double.PositiveInfinity;
        var result = new List<T>();
        foreach (var row in rows.OrderBy(bytes).ThenBy(loss).ThenBy(key, StringComparer.Ordinal))
        {
            double k = loss(row);
            if (!double.IsFinite(k) || k >= best) continue;
            result.Add(row);
            best = k;
        }
        return result.ToArray();
    }

    // Input is ascending Pareto order. Reserve both endpoints first. An accepted
    // budget never moves. Cap the global gap at the span of one local doubling.
    internal static List<T> Compact<T>(IReadOnlyList<T> ordered, Func<T,ulong> bytes, double fraction,
        Action<T,T>? omit = null)
    {
        if (ordered.Count <= 2 || fraction <= 0) return ordered.ToList();
        var last = ordered[^1];
        ulong span = bytes(last) - bytes(ordered[0]);
        bool Close(T a, T b) => bytes(b) - bytes(a) < fraction * Math.Min(span, bytes(a));
        var kept = new List<T> { ordered[0] };
        for (int i = 1; i < ordered.Count - 1; ++i)
        {
            var x = ordered[i];
            if (Close(kept[^1], x)) omit?.Invoke(x, kept[^1]);
            else if (Close(x, last)) omit?.Invoke(x, last);
            else kept.Add(x);
        }
        kept.Add(last);
        return kept;
    }

    internal static Choice[] Axis(IEnumerable<Choice> rows, string axis) =>
        Pareto(rows.Where(r => !SelectionArchive.Native(r.Key) && r.ScoreIssue == null && r.Kld != null &&
            SizeChoice.Bytes(r, axis) > 0), r => (ulong)SizeChoice.Bytes(r, axis)!.Value,
            r => r.Kld!.Value, r => r.Key);

    internal static HashSet<string> Defaults(Choice[] frontier, string axis, double fraction) =>
        Compact(frontier, r => (ulong)SizeChoice.Bytes(r, axis)!.Value, fraction).Select(r => r.Key).ToHashSet();

    internal static SavedRun Replay(SavedRun run, double gap)
    {
        var pool = run.Rows.Where(x => x.Map != null && x.ScoreIssue == null && x.Kld != null &&
            x.Trunk > 0 && x.Bytes > x.Component).ToArray();
        if (pool.Length != run.Rows.Length)
            Console.WriteLine($"Excluded {run.Rows.Length-pool.Length} unresolved rows. Partial recovery is available without --replay.");
        var scored = Axis(pool, "trunk");
        var main = Axis(pool, "main");
        var enabled = Defaults(scored, "trunk", gap);
        var union = scored.Concat(main).DistinctBy(r => r.Key).Select(r => r with
        {
            Curated = enabled.Contains(r.Key), Omission = enabled.Contains(r.Key) ? null : "frontier alternative"
        }).ToArray();
        var maps = union.Select(r => r.Map).ToHashSet();
        Console.WriteLine($"Resolved {pool.DistinctBy(r => r.Map).Count()} compressed maps. Scored {scored.Length}, deployment {main.Length}, union {union.Length}.");
        return run with { Rows = union, Recipes = run.Recipes.Where(p => maps.Contains(p.Key)).ToDictionary() };
    }
}
