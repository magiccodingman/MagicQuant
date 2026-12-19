using System.Text.RegularExpressions;

namespace MagicQuant.Services;

internal sealed record FrontierChart(string Cohort, string Profile, bool Engram, ChartSample[] Points)
{
    internal string Reference => Points[0].Reference;
    internal HashSet<(long,double)> Original { get; } = Pareto(Points.Where(x => x.Original));
    internal HashSet<(long,double)> Combined { get; } = Pareto(Points);
    internal string Basis => Engram ? "Deployment GB excluding Engram" : "Full deployment GB";
    internal int ProviderCount => Points.Count(p => p.Original);
    private static HashSet<(long,double)> Pareto(IEnumerable<ChartSample> points) =>
        FrontierCuration.Pareto(points, x => checked((ulong)x.Bytes), x => x.Kld, x => x.Map)
            .Select(x => (x.Bytes,x.Kld)).ToHashSet();

    internal static string Panel(string family)
    {
        var match = Regex.Match(family, @"^(?:IQ|TQ|Q|MXFP|NVFP|FP|BF|F)([0-9]+)(?:_|$)", RegexOptions.IgnoreCase);
        return match.Success ? match.Groups[1].Value + "-bit" : family;
    }

    internal static IEnumerable<FrontierChart> Collect(IEnumerable<ReleaseEntry> entries)
    {
        // Read once per input snapshot, including campaigns with zero distributed files.
        var all = entries.Select(x => x.Input.Run).DistinctBy(r => r.Id)
            .SelectMany(r => (r.Measurements ?? []).Select(p => new { Run = r, Point = p }));
        foreach (var group in all.GroupBy(x => new
        {
            x.Run.Source, x.Point.Reference, x.Point.Corpus, x.Point.Evaluator, x.Point.Contract,
            Engram = ArtifactSizeDisplay.IsEngramComponent(x.Run.ComponentNames ?? [])
        }).OrderBy(g => g.Key.Source, StringComparer.Ordinal).ThenBy(g => g.Key.Reference, StringComparer.Ordinal))
        {
            // A hybrid alias never receives credit for rediscovering a provider map.
            var points = group.Select(x => x.Point).GroupBy(x => x.Map)
                .SelectMany(g => g.Any(p => p.Original) ? g.Where(p => p.Original)
                    .DistinctBy(p => (p.Provider,p.Family,p.Observation)) : g.DistinctBy(p => p.Observation))
                .OrderBy(p => p.Map,StringComparer.Ordinal).ThenBy(p => p.Provider,StringComparer.Ordinal).ToArray();
            if (points.Length == 0) continue;
            yield return new(BenchmarkEvidenceService.HashJson(group.Key), group.First().Run.SourceProfile ?? "Source",
                group.Key.Engram, points);
        }
    }
}
