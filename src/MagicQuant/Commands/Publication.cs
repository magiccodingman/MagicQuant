using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using MagicQuant.Runtime;

namespace MagicQuant.Commands;

public sealed class Publication : ICommand
{
    private const string Usage = """
        magicquant publication --list DIR
        magicquant publication --recover FRONTIER --config YAML --campaign ID [--stage A4] --save SNAPSHOT [--replay] [--review]
        magicquant publication --runs SNAPSHOT[,SNAPSHOT] --plan FILE --output DIR
        magicquant publication --plan FILE [--cap-gb GB --basis main|total|trunk] [--edit] [--prepare] [--preview-card FILE] [--write [--approve-writes]]
        magicquant publication --index FILE_OR_OWNER/REPO [--id ID --config YAML --output DIR --write [--approve-writes]]
        """;

    public async Task Run(List<CliArg> args)
    {
        if (args.Any(a => a.Name == "help")) { Console.WriteLine(Usage); return; }
        var opts = args.ToDictionary(a => a.Name!, a => a.Value);
        string Need(string key) => !string.IsNullOrWhiteSpace(opts.GetValueOrDefault(key)) ? opts[key]! :
            throw new ArgumentException($"Missing --{key}");
        bool Has(string key) => opts.ContainsKey(key);
        string[] flags = ["prepare", "replay", "review", "edit", "write", "approve-writes"];
        string[] values = ["cap-gb", "basis", "list", "recover", "config", "campaign", "stage", "save", "runs", "plan", "output", "preview-card", "index", "id"];
        foreach (var (key, value) in opts)
            if (!values.Contains(key) && !(flags.Contains(key) && string.IsNullOrEmpty(value)))
                throw new ArgumentException($"Unknown or invalid --{key}");
        if (new[] { "list", "recover", "plan", "index" }.Count(Has) != 1)
            throw new ArgumentException(Usage);
        if (Has("prepare") && Has("write")) throw new ArgumentException("Use --prepare separately from --write.");
        var ct = RunCancellation.Token;
        string[] allowed = Has("index") ? ["index", "id", "config", "output", "write", "approve-writes"] :
            Has("list") ? ["list", "edit", "save", "output"] :
            Has("recover") ? ["recover", "config", "campaign", "stage", "save", "replay", "review"] :
            ["plan", "prepare", "runs", "output", "cap-gb", "basis", "preview-card", "edit", "write", "approve-writes"];
        if (opts.Keys.Except(allowed).Any() || Has("approve-writes") && !Has("write") ||
            Has("index") && Has("write") && !Has("id"))
            throw new ArgumentException(Usage);
        if (Has("edit") && Console.IsInputRedirected) throw new ArgumentException("Editing needs a terminal.");
        if (Has("list"))
        {
            var files = Directory.EnumerateFiles(Need("list"), "*.selection.json", new EnumerationOptions
            {
                RecurseSubdirectories = true,
                AttributesToSkip = FileAttributes.ReparsePoint
            }).Order().ToArray();
            var choices = new List<string>();
            foreach (var file in files)
            {
                var run = SelectionArchive.Load(file);
                choices.Add(run.Id);
                Console.WriteLine($"{run.Id} {file} ({run.Rows.Count(x => x.Curated)} curated of {run.Rows.Length})");
            }
            if (Has("edit"))
            {
                Console.Write("Campaign IDs separated by commas, or Enter to cancel > ");
                string? line = Console.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) return;
                var paths = line.Split(',', StringSplitOptions.TrimEntries).Select(id =>
                    files[Enumerable.Range(0, files.Length).Single(i => choices[i] == id)]);
                string save = Path.GetFullPath(Need("save"));
                if (File.Exists(save)) throw new IOException("Use a new plan path.");
                PublicationPlan.Create(paths, Need("output"), Path.GetDirectoryName(save)!).Save(save);
            }
            return;
        }
        if (Has("recover"))
        {
            if (Has("review") && (!Has("replay") || Console.IsInputRedirected))
                throw new ArgumentException("--review needs --replay and an interactive terminal.");
            var cfg = MagicQuantYamlLoader.Read([new CliArg { Name = "config", Value = Need("config") }]).Settings;
            Config.Load(cfg);
            var run = SelectionArchive.Recover(Need("recover"), Need("campaign"), cfg,
                Path.Combine(cfg.Paths.ModelDir ?? throw new ArgumentException("Missing model_dir"), "MagicQuant"),
                opts.GetValueOrDefault("stage"), Has("replay"));
            if (File.Exists(Need("save"))) throw new IOException("Use a new recovered snapshot filename.");
            await SelectionArchive.Save(Need("save"), run, ct);
            if (Has("review"))
            {
                await new FrontierReview(run, Config.SelectionMinimumNeighborGapFractionOfGlobalSpan)
                    .ReviewSnapshot(Need("save"), ct);
                return;
            }
            foreach (var x in run.Rows) Console.WriteLine($"{x.Id(run.Id)} {x.Label} missing [{string.Join(", ", x.Missing)}]");
            return;
        }
        if (Has("index"))
        {
            await ReadIndex(Need("index"), opts.GetValueOrDefault("id"), opts.GetValueOrDefault("config"),
                opts.GetValueOrDefault("output"), Has("write"), Has("approve-writes"), ct);
            return;
        }
        string fileName = Path.GetFullPath(Need("plan"));
        if (Has("runs"))
        {
            if (File.Exists(fileName)) throw new IOException("Plan exists. Load without --runs.");
            var starter = PublicationPlan.Create(Need("runs").Split(',', StringSplitOptions.TrimEntries), Need("output"),
                Path.GetDirectoryName(fileName)!);
            starter.Save(fileName);
        }
        var plan = PublicationPlan.Read(fileName);
        if (Has("output")) plan.Output = Path.GetFullPath(Need("output"));
        bool edit = Has("edit");
        while (true)
        {
            var rows = ReleaseNames.Assign(plan);
            foreach (var source in rows.Where(e => e.Item.Action != "exclude").DistinctBy(e => e.Item.Run))
                Console.WriteLine($"{source.Input.Policy.Label} base_model {(source.Item.BaseModels?.Length > 0 ? string.Join(", ", source.Item.BaseModels) : "unspecified")}");
            if (Has("cap-gb"))
                foreach(var group in rows.GroupBy(r=>r.Item.Run))
                {
                    string axis=opts.GetValueOrDefault("basis") ?? "main";
                    var best=SizeChoice.Best(group.Where(e=>e.Item.Action!="exclude").Select(e=>e.Input.Row),axis,Need("cap-gb"));
                    Console.WriteLine($"Best {group.Key} {axis} {Need("cap-gb")} GB: {best?.Id(group.Key)??"none"} KLD {best?.Kld}");
                }
            foreach (var e in rows)
            {
                Console.WriteLine($"{e.Item.Id} {e.Input.Row.Label} {(e.Input.Row.Curated ? "curated" : "frontier")} {e.Input.Row.Omission} {e.Item.Band} {e.Item.Explanation} [{string.Join(", ", e.Item.ScoredEncodings ?? [])}]");
                if (e.Input.Row.Missing.Length > 0) Console.WriteLine("  Missing " + string.Join(", ", e.Input.Row.Missing));
                if (ReleaseWriter.Problem(e, plan.Output) is string issue) Console.WriteLine("  " + issue);
            }
            foreach (var group in ReleaseNames.Equivalent(rows))
                Console.WriteLine($"Equivalent payloads {string.Join(", ", group.Select(e => e.Item.Id))}. share_equivalent_builds = {plan.ShareEquivalentBuilds}");
            Console.WriteLine("Write immutable recipe metadata and update magicquant-release.json and README.md. Distribute only the indexed files, mapping Card to README.md.");
            WritePreview.Print(plan.Output, rows.Select(e => ReleaseWriter.Preview(e, plan.Output))
                .DistinctBy(x => x.Action == "build" ? x.File : x.Id), Console.Out);
            Console.WriteLine($"Publication mode {plan.UploadMode}  {plan.Repository}  {plan.HubTarget}");
            if (plan.UploadMode != "local")
            {
                var builds = StreamingPublication.Builds(rows);
                long? largest = builds.Any(x => x.Input.Row.Bytes == null) ? null : builds.Select(x => x.Input.Row.Bytes).DefaultIfEmpty(0L).Max();
                var peak = plan.UploadMode == "keep" ? builds.Sum(x => x.Input.Row.Bytes) : largest;
                string estimate = largest == null ? "unknown" : $"{peak / 1e9:F3} GB";
                Console.WriteLine($"Projected peak model storage {estimate}. Allow extra space for scratch, metadata and Xet cache.");
                Console.WriteLine("Requires hf auth login and huggingface_hub 2.8+ with hf_xet. Use --prepare for offline review.");
            }
            if (edit)
            {
                for (int n = 0; n < plan.Runs.Count; n++)
                    Console.WriteLine($"Run {n + 1} {plan.Runs[n].Label}  filename_tag={plan.Runs[n].FilenameTag}  base_model={plan.Runs[n].BaseModel}");
                Console.WriteLine("recipe publishes a named rebuildable finalist without a GGUF. exclude leaves it out of the release entirely.");
                Console.WriteLine("Type local, or keep|stream owner/repo existing|new-private|new-public. Stream removes verified job builds. Keep retains them.");
                Console.Write("base RUN owner/repo, tag RUN VALUE (e.g. tag 1 NVFP4, tag 1 - to clear), ID build|link|recipe|exclude, save, back or cancel > ");
                string? line = Console.ReadLine()?.Trim();
                if (line is null or "cancel" or "") return;
                if (line == "back") { plan = PublicationPlan.Read(fileName); continue; }
                if (line != "save")
                {
                    var pair = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (line == "local") plan.UploadMode = "local";
                    else if (pair.Length == 3 && pair[0] is "stream" or "keep")
                    {
                        var settings = new PublicationPlan { UploadMode = pair[0], Repository = pair[1], HubTarget = pair[2] };
                        StreamingPublication.Validate(settings);
                        plan.UploadMode = pair[0];
                        plan.Repository = pair[1];
                        plan.HubTarget = pair[2];
                    }
                    else if (pair.Length == 3 && pair[0] == "base" && int.TryParse(pair[1], out int runIndex)
                        && runIndex > 0 && runIndex <= plan.Runs.Count)
                    {
                        var change = new RunPolicy { BaseModel = pair[2] == "-" ? "" : pair[2] };
                        try { change.SourceRepos(); plan.Runs[runIndex - 1].BaseModel = change.BaseModel; }
                        catch (InvalidDataException ex) { Console.WriteLine(ex.Message); }
                    }
                    else if (pair.Length == 3 && pair[0] == "tag" && int.TryParse(pair[1], out int number)
                        && number > 0 && number <= plan.Runs.Count && (pair[2] == "-" || RunPolicy.ValidTag(pair[2])))
                        plan.Runs[number - 1].FilenameTag = pair[2] == "-" ? "" : pair[2];
                    else if (pair.Length == 2 && rows.Any(e => e.Item.Id == pair[0]) && pair[1] is "build" or "recipe" or "link" or "exclude")
                        plan.Actions[pair[0]] = pair[1];
                    else Console.WriteLine("Unknown command, invalid tag or row.");
                    continue;
                }
                plan.Save(fileName);
                edit = false;
            }
            if (Has("preview-card"))
            {
                string card = Path.GetFullPath(Need("preview-card"));
                if (File.Exists(card)) throw new IOException("Use a fresh preview filename.");
                var charts = await ChartAsset.Write(Path.GetDirectoryName(card)!, plan.Prefix, rows, ct);
                await using var preview = new FileStream(card, FileMode.CreateNew);
                await preview.WriteAsync(System.Text.Encoding.UTF8.GetBytes(ReleaseCard.Render(plan, rows, charts)), ct);
            }
            StreamingPublication.Validate(plan);
            if (Has("prepare"))
            {
                await StreamingPublication.Prepare(plan, rows, ct);
                return;
            }
            if (!Has("write")) return;
            if (plan.UploadMode != "local")
            {
                if (Console.IsInputRedirected || Has("approve-writes"))
                    throw new ArgumentException("Hub publication requires interactive repository confirmation.");
                if (rows.All(e => e.Item.Action == "exclude") || rows.Any(e => ReleaseWriter.Problem(e, plan.Output) != null))
                    throw new InvalidDataException("Resolve preview issues before publishing.");
                await StreamingPublication.Prepare(plan, rows, ct);
                var client = new HubClient(plan.Output);
                var account = await client.Call(new { op = "identity" }, ct);
                Console.WriteLine($"Authenticated as {account}. Target {plan.Repository} ({plan.HubTarget}).");
                Console.WriteLine("A staging branch is visible to repository readers. Matching names, README and release index will be updated on main. Other remote files remain.");
                Console.WriteLine(plan.UploadMode == "stream" ? "Remove each newly staged model after remote verification." : "Keep local models.");
                Console.Write($"Type publish {plan.Repository} to proceed, back to edit, or Enter to cancel > ");
                var answer = Console.ReadLine();
                if (answer == "back") { edit = true; continue; }
                if (answer != "publish " + plan.Repository) return;
                await new StreamingPublication(client).Publish(plan, rows, ct);
                return;
            }
            if (rows.Any(e => ReleaseWriter.Problem(e, plan.Output) != null)) throw new InvalidDataException("Resolve preview issues before writing.");
            if (!WritePreview.Confirm(Has("approve-writes"), Console.In, Console.Out, Console.IsInputRedirected))
            {
                if (Console.IsInputRedirected) throw new OperationCanceledException();
                edit = true;
                continue;
            }
            await ReleaseWriter.Write(plan, rows, ct);
            return;
        }
    }

    private static async Task ReadIndex(string path, string? id, string? config, string? output, bool write, bool approved, CancellationToken ct)
    {
        bool remote = !File.Exists(path) && Regex.IsMatch(path, @"\A[\w.-]+/[\w.-]+\z");
        using var http = new HttpClient { MaxResponseContentBufferSize = 32 * 1024 * 1024 };
        async Task<byte[]> Read(string relative) => remote
            ? await http.GetByteArrayAsync($"https://huggingface.co/{path}/resolve/main/{relative}", ct)
            : await File.ReadAllBytesAsync(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, relative), ct);
        if (remote) Console.WriteLine("Downloading index metadata and, if selected, one recipe. No model downloads.");
        var index = JsonSerializer.Deserialize<ReleaseIndex>(remote ? await Read(ReleaseWriter.Index) : await File.ReadAllBytesAsync(path, ct));
        if (index?.Version != 1) throw new InvalidDataException("Unsupported release version.");
        if (id == null)
        {
            foreach (var x in index.Items) Console.WriteLine($"{x.Id} {x.Run} {(x.UpstreamUrls is { Length: > 0 } ? string.Join(" ", x.UpstreamUrls) : x.Name)} {x.Action} {x.Band}");
            return;
        }
        var item = index.Items.Single(x => x.Id == id);
        if (!Regex.IsMatch(item.Id, "^[0-9a-f]{24}$") || !Regex.IsMatch(item.Run, "^[0-9a-f]{16}$") ||
            (item.Manifest != $"recipes/{item.Run}/{id}.json" &&
             !Regex.IsMatch(item.Manifest, $@"\Arecipes/[a-f0-9]{{32}}/{item.Run}/{id}\.json\z")) || !Regex.IsMatch(item.Name, @"\A[A-Za-z0-9][A-Za-z0-9._-]*\.gguf\z"))
            throw new InvalidDataException("Unsafe release path.");
        var data = await Read(item.Manifest);
        if (Convert.ToHexStringLower(SHA256.HashData(data)) != item.Sha256) throw new InvalidDataException("Recipe digest mismatch.");
        var run = JsonSerializer.Deserialize<SavedRun>(data)!;
        var row = run.Rows.Single();
        if (run.Version != 1 || run.Id != item.Run || row.Id(run.Id) != id) throw new InvalidDataException("Recipe identity mismatch.");
        if (run.PublicationName != null && (run.PublicationName != item.Name || run.FilenameTag != item.FilenameTag))
            throw new InvalidDataException("Release name does not match the recipe manifest.");
        Console.WriteLine($"Local output {item.Name}");
        if (row.HeaderState == "unknown") Console.WriteLine("Historical header unknown. Recipe replay only, with fresh metadata.");
        Console.WriteLine($"Recipe recreation only. Needs native GGUF {run.Source}, configured runtime and scratch. Fresh encoding requires imatrix {run.Matrix ?? "none"} and encoder {row.Encoder ?? "unknown"}.");
        ReleaseWriter.Check(run, row);
        if (!write) { Console.WriteLine($"Projected {row.Bytes / 1e9:F3} GB"); return; }
        if (config == null || output == null) throw new ArgumentException("Supply --config and --output.");
        string directory = Path.GetFullPath(output);
        bool exists = File.Exists(Path.Combine(directory, item.Name));
        WritePreview.Print(directory, [new(id, item.Name, run.Source, exists ? "present" : "build", row.Bytes)], Console.Out);
        if (exists) throw new IOException("Existing model was not verified. Choose another directory.");
        if (!WritePreview.Confirm(approved, Console.In, Console.Out, Console.IsInputRedirected)) throw new OperationCanceledException();
        await ReleaseWriter.Clone(run, directory, item.Name, config, ct);
    }
}
