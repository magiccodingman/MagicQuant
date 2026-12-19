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
            string tag = x.Policy.FilenameTag.Length == 0 ? "no added filename tag" : $"filename tag `{x.Policy.FilenameTag}`";
            b.AppendLine($"> - **{label}** ({tag}) → {source}");
        }
        b.AppendLine(">").AppendLine("> Upstream links lead to the original provider files. Scores describe locally evaluated recipes and can differ from those downloads.");
    }

    internal static string Render(PublicationPlan plan, IEnumerable<ReleaseEntry> all, ChartAsset[]? charts = null)
    {
        var rows = all.Where(x => x.Item.Action != "exclude").ToArray();
        var bases = rows.DistinctBy(x => x.Item.Run).SelectMany(x => x.Input.Policy.SourceRepos())
            .Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        var runs = rows.Select(e => e.Input.Run).DistinctBy(r => r.Id).ToArray();
        var licenses = runs.Select(r => r.CardLicense).Distinct().ToArray();
        var license = plan.License.Length > 0 ? plan.License : licenses.Length == 1 ? licenses[0] : null;
        var tags = plan.Tags.Length > 0 ? plan.Tags : runs.SelectMany(r => r.CardTags ?? []).ToArray();
        var fields = new Dictionary<string,object?>();
        if (!string.IsNullOrWhiteSpace(license)) fields["license"] = license;
        if (bases.Length > 0) fields["base_model"] = bases;
        if (tags.Length > 0) fields["tags"] = tags.Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        string modelTitle = runs.Length == 1 && !string.IsNullOrWhiteSpace(runs[0].CardTitle) ? runs[0].CardTitle! : plan.Prefix;
        string heading = plan.Heading == "MagicQuant selection" ? $"MagicQuant Hybrids - {modelTitle}" : plan.Heading;
        bool combined = rows.Select(x => x.Item.Run).Distinct().Skip(1).Any();
        string mark = combined ? "<sup>*</sup>" : "";
        bool engram = rows.Any(e => ArtifactSizeDisplay.IsEngramComponent(e.Input.Run.ComponentNames ?? []));
        long? Main(ReleaseEntry e) => (e.Item.BuiltBytes ?? e.Input.Row.Bytes) -
            (ArtifactSizeDisplay.IsEngramComponent(e.Input.Run.ComponentNames ?? []) ? e.Input.Row.Component : 0);
        string ShortName(string file)
        {
            string name = file.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? file[..^5] : file;
            if (name.StartsWith(plan.Prefix + "-",StringComparison.Ordinal))
                name = name[(plan.Prefix.Length+1)..];
            return Clean(plan.DisplayPrefix.Length == 0 ? name : plan.DisplayPrefix + "-" + name);
        }
        void Table(StringBuilder b, string? title, IEnumerable<ReleaseEntry> entries)
        {
            if (!entries.Any())
            {
                if (title == null) b.AppendLine("This release contains rebuildable recipes only.");
                return;
            }
            if (title != null) b.AppendLine().AppendLine("## " + title).AppendLine();
            b.AppendLine($"| Model | KLD{mark} | PPL Δ %{mark} |{(engram ? " Main GB |" : "")} Total GB |");
            b.AppendLine(engram ? "|---|---:|---:|---:|---:|" : "|---|---:|---:|---:|");
            foreach (var entry in entries.OrderByDescending(Main))
            {
                var (x,item) = entry;
                var r = x.Row;
                string name = ShortName(item.Name);
                if (item.Action == "link")
                {
                    name = Clean(string.Join("-", new[] { plan.DisplayPrefix, x.Policy.FilenameTag, r.Provider,
                        PublicationBands.Conventional(x) ?? item.Band }.Where(v => v.Length > 0)));
                    if (r.CanLink)
                    {
                        var urls = r.Donor!.Links;
                        name += " " + string.Join(" ",urls.Select((url,i) =>
                            $"[{(urls.Length == 1 ? "↗" : (i+1).ToString(CultureInfo.InvariantCulture))}]({url})"));
                    }
                    else name += " (unresolved provider link)";
                }
                else if (item.Action == "build" && item.BuiltBytes != null)
                    name = $"[{name}](./{item.Name})";
                else if (item.Action == "recipe" && item.Sha256.Length > 0)
                    name = $"[{name}](./{item.Manifest})";
                if (r.ScoreIssue != null) name += " (unresolved measurement)";
                double? delta = x.Run.NativePpl > 0 ? (r.Ppl / x.Run.NativePpl - 1) * 100 : null;
                string main = engram ? $" {Gb(Main(entry))} |" : "";
                b.AppendLine($"| {name} | {Metric(r.Kld)} | {delta?.ToString("F3", CultureInfo.InvariantCulture) ?? "—"} |{main} {Gb(item.BuiltBytes ?? r.Bytes)} |");
            }
        }
        return ReadmeGenerationService.RenderCard(heading, fields,
            rows.Any(e => e.Item.Name.Contains("-ORG-",StringComparison.Ordinal)),
            rows.Any(e => e.Input.Row.Label.EndsWith("-preserved") || e.Input.Row.Label.EndsWith("-competitive")),
            notice: b =>
            {
                if (plan.Title != "MagicQuant selection" && plan.Title.Length > 0) b.AppendLine(plan.Title).AppendLine();
                if (plan.Metadata.Length > 0) b.AppendLine(plan.Metadata).AppendLine();
                if (engram) b.AppendLine("Main GB includes MTP and file overhead. Total GB also includes Engram.");
                if (rows.Any(e => e.Item.Action == "link"))
                    b.AppendLine("Upstream downloads use ↗ or numbered links for individual shards. Sizes shown are for the measured recipes.");
                if (rows.Any(e => e.Item.Action == "build" && e.Item.BuiltBytes == null))
                    b.AppendLine("Preview only. Local file sizes are estimates until the models are built.");
            },
            survivors: b =>
            {
                Table(b, null, rows.Where(x => x.Item.Action != "recipe"));
                if (combined) ReferenceNote(b, rows);
                else b.AppendLine().AppendLine("KLD and PPL Δ compare the local recipes with the original source.");
            },
            supplemental: b =>
            {
                ChartAsset.Describe(b, charts ?? []);
                Table(b, "Other finalists you can rebuild", rows.Where(x => x.Item.Action == "recipe"));
            },
            rebuild: b =>
            {
                string index = string.IsNullOrEmpty(plan.Repository) ? ReleaseWriter.Index : plan.Repository;
                if (index != ReleaseWriter.Index && !System.Text.RegularExpressions.Regex.IsMatch(index, @"\A[\w.-]+/[\w.-]+\z"))
                    throw new ArgumentException("Repository should be owner/repo.");
                var example = rows.FirstOrDefault(x => x.Item.Action == "recipe") ?? rows.FirstOrDefault(x => x.Input.Row.Map != null);
                b.AppendLine("Use the latest MagicQuant for newer releases. For Magic Man releases through Qwen3.8-27B inclusive install version 0.1.2. Supply the matching original GGUF, calibration and configured runtime locally. Reproducing a recipe does not guarantee byte identity.");
                b.AppendLine("```bash").AppendLine("dotnet tool install --global MagicQuant");
                b.AppendLine($"magicquant publication --index {index}");
                if (example != null) b.AppendLine($"# Local output: {example.Item.Name}").AppendLine($"magicquant publication --index {index} --id {example.Item.Id} --config source.yaml --output ./clone --write");
                b.AppendLine("```").AppendLine("[MagicQuant](https://github.com/magiccodingman/MagicQuant) · [Publication guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/publication.md)");
            },
            credits: b =>
            {
                b.AppendLine("<details>").AppendLine("<summary>Provider credits</summary>").AppendLine().AppendLine(plan.Credits);
                foreach (string repo in rows.SelectMany(x => x.Input.Run.Providers).Select(d => d.Repo).Distinct().Order())
                    b.AppendLine($"- Learned recipes from [{repo}](https://huggingface.co/{repo})");
                b.AppendLine().AppendLine("</details>");
            },
            metadata: b =>
            {
                b.AppendLine($"[Release index](./{ReleaseWriter.Index}) · Filenames, source models and recipe manifests");
                b.AppendLine().AppendLine("<details><summary>Measurement references and recipe details</summary>").AppendLine();
                foreach (var x in rows.DistinctBy(x => x.Item.Run).Select(e => e.Input))
                    b.AppendLine($"- {Clean(x.Policy.Label)} {x.Policy.Link} {x.Policy.Credit} · source `{x.Run.Source}` · PPL reference `{x.Run.PplReference ?? "unknown"}` ({Metric(x.Run.NativePpl)})");
                b.AppendLine().AppendLine("Size bands describe the local recipe. P preserves native formats. C permits competitive compression. Exact assignments and contributors are in each recipe manifest.").AppendLine();
                foreach (var (x,item) in rows)
                {
                    var r = x.Row;
                    string name = item.Action == "link" ? Clean(r.Provider+"-"+r.Family) : ShortName(item.Name);
                    string link = item.Sha256.Length > 0 ? $"[{name}](./{item.Manifest})" : name;
                    b.AppendLine($"- {link} · {Clean(x.Policy.Label)} · {Clean(r.Family)} · {string.Join(", ",item.ScoredEncodings ?? [])} · scored trunk {Gb(r.Trunk)} GB · MTP {Gb(r.Mtp)} GB · component {Gb(r.Component)} GB · header {r.HeaderState}");
                }
                b.AppendLine().AppendLine("</details>");
            });
    }
}
