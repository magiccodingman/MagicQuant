using System.Globalization;
using System.Text.RegularExpressions;

namespace MagicQuant.Services;

// Pure projection over captured metadata. No model reads or discovery dependencies.
internal static class PublicationBands
{
    private sealed record Profile(ReleaseInput Input, long? Parameters, string[] Types, string? Conventional);
    internal sealed record Result(string Band, string Reason, string Provider, string[] Types);
    private static readonly Regex Encoding = new(@"(?:^|[-.])(?<q>[IT]?Q[1-8](?:_[A-Z0-9]+)*|BF16|F16|F32)(?:$|[-.])",
        RegexOptions.CultureInvariant | RegexOptions.IgnoreCase);
    internal static string? Conventional(ReleaseInput x)
    {
        if (!x.Row.Pure && !Builtin(x)) return null;
        foreach (string? value in new[] { x.Row.Family, x.Row.Donor?.File, x.Row.Label })
            if (Encoding.Match(value ?? "") is { Success: true } match)
                return match.Groups["q"].Value.ToUpperInvariant();
        return null;
    }

    internal static bool Builtin(ReleaseInput x) => !x.Row.Pure && x.Row.Key.Split(':') is { Length: 10 } parts &&
        parts.Skip(1).All(p => p == "0") && x.Row.Provider is "LM" or "llama.cpp";

    private static Profile Describe(ReleaseInput x)
    {
        string? conventional = Conventional(x);
        if (x.Row.Trunk == null || x.Row.Map == null || !x.Run.Recipes.TryGetValue(x.Row.Map, out var recipe))
            return new(x, null, [], conventional);
        var omit = (x.Run.ComponentNames ?? []).Concat(x.Run.MtpNames ?? []).ToHashSet(StringComparer.Ordinal);
        var entries = recipe.Entries.Where(t => !omit.Contains(t.TensorName)).ToArray();
        var types = entries.Select(t => t.Type).Distinct().Order(StringComparer.Ordinal).ToArray();
        if (entries.Sum(t => t.Length) != x.Row.Trunk) return new(x, null, types, conventional);
        long total = 0;
        foreach (var t in entries)
        {
            long n = 1;
            foreach (var dim in t.Shape.Split(','))
            {
                if (!long.TryParse(dim, NumberStyles.None, CultureInfo.InvariantCulture, out long d) ||
                    d <= 0 || n > long.MaxValue / d) return new(x, null, types, conventional);
                n *= d;
            }
            if (total > long.MaxValue - n) return new(x, null, types, conventional);
            total += n;
        }
        return new(x, total > 0 ? total : null, types, conventional);
    }

    internal static Dictionary<string, Result> Classify(List<ReleaseInput> inputs, KeyValuePair<string, double>[] anchors)
    {
        var profiles = inputs.Select(Describe).ToArray();
        var local = profiles.Where(p => p.Parameters != null && p.Input.Run.SourceProfile == "BF16" &&
            p.Conventional != null && p.Input.Row.Replay == null && !p.Types.Any(IsFp4) &&
            (!p.Conventional.StartsWith("IQ", StringComparison.Ordinal) || p.Types.Any(t => t.StartsWith("IQ", StringComparison.Ordinal)))).ToArray();
        var nativeScales = profiles.Where(p => p.Input.Run.SourceProfile == "NVFP4" && p.Types.Contains("NVFP4"))
            .Select(p => p.Parameters).ToHashSet();
        var results = new Dictionary<string, Result>();
        foreach (var p in profiles)
        {
            var x = p.Input;
            string provider = x.Row.Pure ? Regex.Replace(x.Row.Provider, "[^A-Za-z0-9]", "") : Builtin(x) ? "LM" : "MQ";
            provider = provider.ToLowerInvariant() switch { "unsloth" => "UD", "bartowski" => "BT", "" => "EXT", _ => provider };
            if (x.Row.Pure && (x.Row.Replay != null || x.Row.Label.EndsWith("-competitive", StringComparison.OrdinalIgnoreCase))) provider += "-C";
            else if (x.Row.Pure && x.Row.Label.EndsWith("-preserved", StringComparison.OrdinalIgnoreCase)) provider += "-P";
            (string band, string why) = Band(p, local, anchors, nativeScales.Contains(p.Parameters));
            results.Add(x.Id, new(band, why, provider, p.Types));
        }
        return results;
    }

    internal static bool IsFp4(string type) => type is "NVFP4" or "MXFP4";
    private static (string, string) Band(Profile p, Profile[] local, KeyValuePair<string, double>[] anchors, bool nativeScale)
    {
        if (p.Input.Row.Trunk is not > 0) return ("Mixed", "Scored bytes unavailable");
        long bytes = p.Input.Row.Trunk.Value;
        if (local.Contains(p)) return (p.Conventional!, "Conventional BF16-source recipe");
        // Never assign an IQ codec from proximity to another recipe's size.
        static bool Suitable(string key) => Regex.IsMatch(key, @"\AQ[2-8](?:_[A-Z0-9]+)*\z");
        var points = local.Where(a => a.Parameters == p.Parameters && Suitable(a.Conventional!))
            .Select(a => (Label: a.Conventional!, Bytes: (decimal)a.Input.Row.Trunk!.Value)).ToArray();
        string basis = "matching BF16";
        if (!points.Any(a => Math.Abs(a.Bytes - bytes) * 8m <= p.Parameters))
        {
            basis = "configured";
            points = anchors.Where(a => Suitable(a.Key)).Select(a => (a.Key, (decimal)a.Value * 1_000_000_000m)).ToArray();
        }
        if (p.Parameters is not long count) return ("Mixed", "Missing comparable scored shapes or component boundaries");
        decimal bpw = 8m * bytes / count;
        string detail = FormattableString.Invariant($"{bpw:F3} scored bits/weight");
        // Do not extrapolate a sparse anchor set to unrelated sizes.
        var nearest = points.OrderBy(a => Math.Abs(a.Bytes - bytes)).ThenBy(a => a.Bytes)
            .ThenBy(a => a.Label, StringComparer.Ordinal).FirstOrDefault();
        if (nearest.Label != null && Math.Abs(nearest.Bytes - bytes) * 8m / count <= 1m)
            return (nearest.Label, detail + FormattableString.Invariant($", nearest {basis} anchor {nearest.Bytes / 1_000_000_000m:G} GB (size only)"));
        if (nativeScale && bpw >= 3.5m && bpw < 5.5m)
            return ("Q4", detail + ", native NVFP4 size class");
        return (bpw is >= 1.5m and < 8.5m ? "Q" + Math.Round(bpw, MidpointRounding.AwayFromZero).ToString(CultureInfo.InvariantCulture) : "Mixed",
            detail + ", generic size class");
    }
}
