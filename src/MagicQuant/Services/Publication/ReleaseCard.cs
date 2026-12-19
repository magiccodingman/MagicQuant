using System.Text;
using System.Globalization;

namespace MagicQuant.Services;

internal static class ReleaseCard
{
    private static string Gb(long? bytes) => bytes is null ? "—" : (bytes.Value / 1e9).ToString("F3", CultureInfo.InvariantCulture);
    private static string Clean(string text) => text.Replace("|", "\\|").ReplaceLineEndings(" ");
    private static string Metric(double? n) => n?.ToString("F6", CultureInfo.InvariantCulture) ?? "—";
    private static void ReferenceNote(StringBuilder b, ReleaseEntry[] rows)
    {
        b.AppendLine().AppendLine("> **\\* How to read KLD and PPL Δ**").AppendLine(">");
        b.AppendLine("> Each campaign compares its recipes with its own original model. A lower KLD means a closer match to that reference. Use these scores to compare recipes within a reference group. They cannot rank different base models.");
        var measured = rows.Select(x => x.Input.Row)
            .Where(r => r.ScoreIssue == null && (r.Kld != null || r.Ppl != null)).ToArray();
        var tests = measured.Select(r => (r.Corpus, r.Evaluator)).Distinct().ToArray();
        if (tests.Length == 1 && tests[0].Corpus is { Length: 64 } && tests[0].Evaluator is { Length: 64 })
            b.AppendLine("> The measured recipes share the same evaluation corpus and evaluator.");
        b.AppendLine(">");
        foreach (var group in rows.GroupBy(r => r.Item.Run))
        {
            var x = group.First().Input;
            string label = string.IsNullOrWhiteSpace(x.Policy.Label) ? group.Key : Clean(x.Policy.Label);
            string source = string.Join(", ", x.Policy.SourceRepos().Select(repo => $"`{repo}`"));
            if (source.Length == 0) source = Clean(x.Run.SourceProfile ?? "original model");
            string tag = group.All(r => r.Item.Action == "link") ? "upstream filenames" :
                x.Policy.FilenameTag.Length == 0 ? "no added filename tag" : $"filename tag `{x.Policy.FilenameTag}`";
            b.AppendLine($"> - **{label}** ({tag}) → {source}");
        }
        b.AppendLine(">").AppendLine("> For upstream links, follow the Source column. Scores describe the local recipe. Provider downloads keep their original names and may differ.");
    }

    internal static string Render(PublicationPlan plan, IEnumerable<ReleaseEntry> all, ChartAsset[]? charts = null)
    {
        var rows = all.Where(x => x.Item.Action != "exclude").ToArray();
        var b = new StringBuilder();
        var bases = rows.DistinctBy(x => x.Item.Run).SelectMany(x => x.Input.Policy.SourceRepos())
            .Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        if (bases.Length > 0)
        {
            b.AppendLine("---").AppendLine("base_model:");
            foreach (string repo in bases) b.AppendLine($"  - {repo}");
            b.AppendLine("---").AppendLine();
        }
        b.AppendLine($"# {plan.Heading}").AppendLine().AppendLine(plan.Title).AppendLine(plan.Metadata);
        foreach (var source in rows.DistinctBy(x => x.Item.Run))
        {
            var p = source.Input.Policy;
            var r = source.Input.Run;
            b.AppendLine($"- {p.Label} ({source.Item.Run}) {p.Link} {p.Credit} · source `{r.Source}` · PPL reference `{r.PplReference ?? "unknown"}` ({Metric(r.NativePpl)})");
        }
        bool combined = rows.Select(x => x.Item.Run).Distinct().Skip(1).Any();
        string mark = combined ? "<sup>*</sup>" : "";
        if (combined) ReferenceNote(b, rows);
        else b.AppendLine().AppendLine("KLD and PPL describe locally measured recipes against each source’s own reference. Compare within a source. Upstream links point to provider files that may use different calibration, tensor assignments or components. Their scores are unknown here.");
        b.AppendLine().AppendLine("Bands compare local weight sizes. The formats column lists actual scored tensor types in the local recipe. Neither describes the contents of an untested upstream download. Sizes are decimal GB. Scored trunk excludes the separate embedding and inactive MTP. With MTP sums their encoded trunk and MTP payloads. Total includes headers and alignment. ~ indicates an estimate for our recipe. Offload moves selected layers onto the GPU. Runtime buffers, context and host placement also affect actual VRAM.");
        void Table(string title, IEnumerable<ReleaseEntry> entries)
        {
            b.AppendLine().AppendLine("## " + title).AppendLine();
            b.AppendLine($"| Model | Size band | Scored formats | Recipe and provider | Source / KLD reference | KLD{mark} | PPL Δ %{mark} | Scored trunk | MTP | Engram | With MTP | Total GB |");
            b.AppendLine("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|");
            foreach (var (x, item) in entries)
            {
                var r = x.Row;
                string model = item.Action switch
                {
                    "link" when r.CanLink => "Upstream " + string.Join(", ", r.Donor!.Links.Select(url => $"[{url.Split('/').Last()}]({url})")),
                    "link" => "Unresolved provider link",
                    "build" when item.BuiltBytes != null => $"[{item.Name}](./{item.Name})",
                    "build" => "Planned " + item.Name,
                    _ => "Recipe only " + item.Name
                };
                double? delta = x.Run.NativePpl > 0 ? (r.Ppl / x.Run.NativePpl - 1) * 100 : null;
                string total = item.BuiltBytes == null ? "~" + Gb(r.Bytes) : Gb(item.BuiltBytes);
                string provenance = Clean(r.Provider + " " + r.Label);
                if (r.HeaderState == "projected") provenance += " · projected deployment";
                if (r.ScoreIssue != null) provenance += " · unresolved measurement";
                if (r.Header == null && r.HeaderState == "unknown") provenance += " · unknown header";
                if (r.Trunk == null) provenance += " · unclassified trunk";
                if (item.Sha256.Length > 0) provenance = $"[{provenance}](./{item.Manifest})";
                b.AppendLine($"| {model} | {item.Band} | {string.Join(", ", item.ScoredEncodings ?? [])} | {provenance} | {Clean(x.Policy.Label)} / {r.Reference?[..Math.Min(r.Reference.Length, 12)] ?? "unknown"} | {Metric(r.Kld)} | {Metric(delta)} | {Gb(r.Trunk)} | {Gb(r.Mtp)} | {Gb(r.Component)} | {Gb(r.Trunk + r.Mtp)} | {total} |");
            }
        }
        Table("Available models", rows.Where(x => x.Item.Action != "recipe"));
        ChartAsset.Describe(b, charts ?? []);
        Table("Other finalists you can rebuild", rows.Where(x => x.Item.Action == "recipe"));
        b.AppendLine().AppendLine("## Credits").AppendLine(plan.Credits);
        foreach (string repo in rows.SelectMany(x => x.Input.Run.Providers).Select(d => d.Repo).Distinct().Order())
            b.AppendLine($"- Learned recipes from [{repo}](https://huggingface.co/{repo})");
        foreach (var row in rows)
        {
            var contributors = row.Input.Row.Contributors ?? [];
            string detail = contributors.Length == 0 ? "" : " · " + string.Join(", ", contributors);
            b.AppendLine($"- {row.Item.Id} · {row.Input.Row.Provider}{detail}");
        }
        b.AppendLine().AppendLine("## Rebuild one recipe").AppendLine();
        string index = string.IsNullOrEmpty(plan.Repository) ? ReleaseWriter.Index : plan.Repository;
        if (index != ReleaseWriter.Index && !System.Text.RegularExpressions.Regex.IsMatch(index, @"\A[\w.-]+/[\w.-]+\z"))
            throw new ArgumentException("Repository should be owner/repo.");
        var example = rows.FirstOrDefault(x => x.Item.Action == "recipe") ?? rows.FirstOrDefault(x => x.Input.Row.Map != null);
        b.AppendLine("Use the latest MagicQuant for newer releases. For Magic Man releases through Qwen3.8-27B inclusive install version 0.1.2. Supply the matching original GGUF, calibration and configured runtime locally. Reproducing a recipe does not guarantee byte identity.");
        b.AppendLine("```bash").AppendLine("dotnet tool install --global MagicQuant");
        b.AppendLine($"magicquant publication --index {index}");
        if (example != null) b.AppendLine($"# Local output: {example.Item.Name}").AppendLine($"magicquant publication --index {index} --id {example.Item.Id} --config source.yaml --output ./clone --write");
        b.AppendLine("```").AppendLine("[MagicQuant](https://github.com/magiccodingman/MagicQuant) · [Publication guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/publication.md)");
        return b.ToString();
    }
}
