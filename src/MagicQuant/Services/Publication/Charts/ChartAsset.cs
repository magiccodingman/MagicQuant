using System.Security.Cryptography;
using System.Text;

namespace MagicQuant.Services;

internal sealed record ChartAsset(FrontierChart Chart, string PathInRepo, string Sha256)
{
    internal static async Task<ChartAsset[]> Write(string output, string model, IEnumerable<ReleaseEntry> entries, CancellationToken ct)
    {
        var assets = new List<ChartAsset>();
        foreach (var chart in FrontierChart.Collect(entries))
        {
            ct.ThrowIfCancellationRequested();
            var data = FrontierPlot.Render(model,chart);
            string digest = Convert.ToHexStringLower(SHA256.HashData(data));
            string relative = $"assets/frontier-{chart.Cohort[..20]}-{digest[..20]}.png";
            string path = Path.Combine(output,relative);
            var dir = Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            if (dir.LinkTarget != null || new FileInfo(path).LinkTarget != null)
                throw new IOException("Linked chart destination.");
            if (File.Exists(path))
            {
                if (SelectionArchive.Digest(path) != digest) throw new IOException("Existing chart content differs.");
            }
            else
            {
                string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
                try
                {
                    await File.WriteAllBytesAsync(temp, data, ct);
                    File.Move(temp,path);
                }
                finally { File.Delete(temp); }
            }
            assets.Add(new(chart,relative,digest));
        }
        return assets.ToArray();
    }

    internal static void Describe(StringBuilder b, ChartAsset[] assets)
    {
        if (assets.Length == 0) return;
        b.AppendLine().AppendLine("## Quantization Frontier").AppendLine()
            .AppendLine("Smaller models are left and lower KLD is down. Compare within each reference. Provider points are assignments evaluated locally against that source, including its preservation rules. Scores do not describe upstream downloads.")
            .AppendLine()
            .AppendLine("Outlined markers show the original providers’ frontier. Solid green marks MagicQuant discoveries on the combined frontier. Smaller marks show other measurements. Each frontier uses the whole cohort before family grouping or publication choices. Overlapping points can coincide.")
            .AppendLine()
            .AppendLine("Panel labels use nominal provider families and size-equivalent hybrid bands. They do not specify every tensor’s encoding. Deployment sizes include MTP where present and serialization overhead.");
        foreach (var a in assets)
        {
            var c = a.Chart;
            int discoveries = c.Points.Where(x => !x.Original).DistinctBy(x => x.Map).Count();
            b.AppendLine().AppendLine($"### {c.Profile}-derived quantizations").AppendLine()
                .AppendLine($"{c.ProviderCount} original recipes and {discoveries} distinct MagicQuant discoveries. **{c.Original.Count} original frontier points · {c.Combined.Count} combined**. {c.Basis} (decimal). KLD reference `{c.Reference[..12]}`.")
                .AppendLine().AppendLine($"![{c.Profile} quantization frontier]({a.PathInRepo})");
        }
    }
}
