using System.Globalization;
using System.Text.RegularExpressions;
using MQ.DB.Models;

namespace MagicQuant.Services;

/// <summary>Parses llama.cpp logs without scheduling work or opening the benchmark database.</summary>
public static class BenchmarkLogParser
{
    public static LlamaBenchMetrics ParseLlamaBench(string logPath)
    {
        var metrics = new LlamaBenchMetrics { LogPath = Path.GetFileName(logPath) };
        if (!File.Exists(logPath))
            return metrics;

        var lines = File.ReadAllLines(logPath);
        int headerIdx = -1;
        for (int i = 0; i < lines.Length; i++)
        {
            if (lines[i].Contains("|") && lines[i].Contains("backend"))
            {
                headerIdx = i;
                break;
            }
        }

        if (headerIdx == -1 || lines.Length <= headerIdx + 2)
            return metrics;

        var headers = lines[headerIdx]
            .Split('|', StringSplitOptions.RemoveEmptyEntries)
            .Select(h => h.Trim())
            .ToList();

        var dataRow = lines[headerIdx + 2]
            .Split('|', StringSplitOptions.RemoveEmptyEntries)
            .Select(d => d.Trim())
            .ToList();

        if (headers.Count != dataRow.Count)
            return metrics;

        var row = headers
            .Zip(dataRow, (h, d) => new { Header = h, Data = d })
            .ToDictionary(x => x.Header, x => x.Data, StringComparer.OrdinalIgnoreCase);

        string tpsStr = row.ContainsKey("t/s")
            ? row["t/s"]
            : (row.ContainsKey("tps") ? row["tps"] : "0");

        var match = Regex.Match(tpsStr, @"([0-9.]+)");
        if (match.Success &&
            double.TryParse(match.Groups[1].Value, NumberStyles.Any, CultureInfo.InvariantCulture, out double tps))
        {
            metrics.Tps = tps;
            metrics.Backend = row.ContainsKey("backend") ? row["backend"] : "unknown";
            metrics.Test = row.ContainsKey("test") ? row["test"] : "unknown";

            if (row.ContainsKey("ngl") &&
                int.TryParse(row["ngl"], NumberStyles.Any, CultureInfo.InvariantCulture, out int ngl))
            {
                metrics.Ngl = ngl;
            }
        }

        return metrics;
    }

    internal static LoaderPlacement ParseLoaderPlacement(IEnumerable<string> logLines, IReadOnlyCollection<string> tensors)
    {
        var lazy = new HashSet<string>(StringComparer.Ordinal);
        var buffers = new List<LoaderModelBuffer>();
        foreach (string line in logLines)
        {
            var named = Regex.Match(line, @"add: tensor (?<name>[^ ]+) [(]size = [^)]*[)] lazy read enabled",
                RegexOptions.CultureInvariant);
            if (named.Success && tensors.Contains(named.Groups["name"].Value, StringComparer.Ordinal))
                lazy.Add(named.Groups["name"].Value);

            var buffer = Regex.Match(line, @"load_tensors:\s+(?<name>\S+) model buffer size\s*=\s*(?<number>[0-9]+(?:[.][0-9]+)?) MiB",
                RegexOptions.CultureInvariant);
            if (buffer.Success && double.TryParse(buffer.Groups["number"].Value, NumberStyles.Float,
                    CultureInfo.InvariantCulture, out double mib) && double.IsFinite(mib))
                buffers.Add(new(buffer.Groups["name"].Value, mib));
        }

        return new(tensors.Order(StringComparer.Ordinal).ToDictionary(
            name => name, name => lazy.Contains(name) ? "lazy-read-reported" : "unobserved", StringComparer.Ordinal), buffers);
    }

    internal static int? ReadActualOffloadLayers(IEnumerable<string> logLines)
    {
        int? layers = null;
        foreach (string line in logLines)
        {
            var match = Regex.Match(line, @"\boffloaded (?<actual>[0-9]+)/(?<total>[0-9]+) layers to GPU\b",
                RegexOptions.CultureInvariant);
            if (!match.Success)
                continue;
            if (!int.TryParse(match.Groups["actual"].Value, out int actual) ||
                !int.TryParse(match.Groups["total"].Value, out int total) || actual > total ||
                (layers.HasValue && layers != actual))
                return null;
            layers = actual;
        }
        return layers;
    }

    public static PplMetrics ParsePerplexity(string logPath, bool allowMissingKld)
    {
        var metrics = new PplMetrics { LogPath = Path.GetFileName(logPath) };

        if (!File.Exists(logPath))
            throw new FileNotFoundException($"Perplexity log file was not created: {logPath}");

        string text = File.ReadAllText(logPath);
        string cleanText = StripAnsi(text);

        var pplMatch = Regex.Match(
            cleanText,
            @"(?:Mean PPL\(Q\)|PPL)\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?:±|\+/-)\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            RegexOptions.IgnoreCase);

        if (!pplMatch.Success)
        {
            throw new InvalidOperationException(
                $"Failed to parse PPL from log: {logPath}\n\nLast log content:\n{cleanText}");
        }

        metrics.Ppl = double.Parse(pplMatch.Groups[1].Value, CultureInfo.InvariantCulture);
        metrics.PplError = double.Parse(pplMatch.Groups[2].Value, CultureInfo.InvariantCulture);

        metrics.ReferencePpl = ReadMatchedReferencePerplexity(cleanText);

        // Verbose timing lines use the "kl_divergence:" logger prefix, so
        // a number after that prefix is not necessarily a divergence statistic.
        const string number = @"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)";
        const string lineStart = @"^[ 	]*(?:\d+(?:\.\d+){3}[ 	]+[A-Z][ 	]+)?";
        const string statisticEnd = @"(?=[ 	]*(?:±|\+/-|?$))";
        const RegexOptions options = RegexOptions.IgnoreCase | RegexOptions.Multiline | RegexOptions.CultureInvariant;
        var kldMatch = Regex.Match(cleanText,
            lineStart + @"Mean[ 	]+(?:KLD|KL(?:[-_ 	]*divergence)?)[ 	]*[:=][ 	]*" + number + statisticEnd,
            options);
        if (!kldMatch.Success)
            kldMatch = Regex.Match(cleanText,
                lineStart + @"(?:KLD|KL[-_ 	]*divergence|KL[-_ 	]*div)[ 	]*[:=][ 	]*" + number + statisticEnd,
                options);

        if (kldMatch.Success)
        {
            metrics.Kld = double.Parse(kldMatch.Groups[1].Value, CultureInfo.InvariantCulture);
        }
        else if (!allowMissingKld)
        {
            throw new InvalidOperationException(
                $"KLD was expected but could not be parsed from log: {logPath}\n\nLast log content:\n{cleanText}");
        }

        return metrics;
    }

    internal static double? ReadMatchedReferencePerplexity(string cleanText)
    {
        var references = Regex.Matches(cleanText, @"^\s*Mean PPL\(base\)[ \t]*:[ \t]*(?<value>[0-9]+(?:[.][0-9]+)?(?:[eE][-+]?[0-9]+)?)[ \t]*(?:±|\+/-)",
            RegexOptions.IgnoreCase | RegexOptions.Multiline | RegexOptions.CultureInvariant);
        if (references.Count == 1 && double.TryParse(references[0].Groups["value"].Value, NumberStyles.Float,
                CultureInfo.InvariantCulture, out double referencePpl) && double.IsFinite(referencePpl) && referencePpl > 0)
            return referencePpl;
        return null;
    }

    public static string StripAnsi(string text) => Regex.Replace(text, @"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "");
}

internal sealed record LoaderModelBuffer(string Name, double MiB);

internal sealed record LoaderPlacement(IReadOnlyDictionary<string, string> Components, IReadOnlyList<LoaderModelBuffer> ModelBuffers);
