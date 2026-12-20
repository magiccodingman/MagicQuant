using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Tomlyn;

namespace MagicQuant.Services;

internal sealed class PublicationPlan
{
    public bool ShareEquivalentBuilds { get; set; }
    public string Title { get; set; } = "MagicQuant selection";
    public string Heading { get; set; } = "MagicQuant selection";
    public string Prefix { get; set; } = "Model";
    public string Output { get; set; } = "";
    public string License { get; set; } = "";
    public string[] Tags { get; set; } = [];
    public string DisplayPrefix { get; set; } = "";
    public string Credits { get; set; } = "";
    public string Metadata { get; set; } = "";
    public string Repository { get; set; } = "";
    public string UploadMode { get; set; } = "local";
    public string HubTarget { get; set; } = "existing";
    public List<RunPolicy> Runs { get; set; } = [];
    public Dictionary<string, string> Actions { get; set; } = new();

    internal static PublicationPlan Read(string file)
    {
        var plan = Toml.ToModel<PublicationPlan>(File.ReadAllText(file));
        string folder = Path.GetDirectoryName(Path.GetFullPath(file))!;
        foreach (var run in plan.Runs) run.Snapshot = Path.GetFullPath(run.Snapshot, folder);
        return plan;
    }
    internal void Save(string file)
    {
        string temp = file + "." + Guid.NewGuid().ToString("N");
        try
        {
            File.WriteAllText(temp, """
                # upload_mode = local (default), keep or stream. Set repository and hub_target before publishing.
                # hub_target = existing, new-private or new-public. Review first with --prepare.
                # share_equivalent_builds optionally coalesces matching physical requests across runs.
                # Paths are local. Use a fresh explicit output directory.
                # Set base_model to the source owner/repo, never a provider used only for learning.
                # Optional filename_tag per run, e.g. "NVFP4". Empty leaves the prefix unchanged.
                # Recipe publishes a named rebuildable entry. Exclude omits it entirely.
                # Each run is pinned to a saved snapshot. Label, link and credit are editable.
                # Default action applies to curated rows. Provider applies to pure external rows.
                # Actions: build, link (direct provider only), recipe, exclude. Others default to recipe.
                # Override individual stable IDs in [actions]. Use preview before write.
                # Anchors map conventional labels to scored decimal GB, excluding Engram and MTP.

                """ + Toml.FromModel(this));
            File.Move(temp, file, true);
        }
        finally { File.Delete(temp); }
    }

    internal static PublicationPlan Create(IEnumerable<string> files, string output, string folder)
    {
        var plan = new PublicationPlan { Output = Path.GetFullPath(output) };
        foreach (string path in files)
        {
            var run = SelectionArchive.Load(path);
            var digest = SelectionArchive.Digest(path);
            string pins = Path.Combine(folder, ".selection-pins");
            Directory.CreateDirectory(pins);
            string pin = Path.Combine(pins, digest + ".json");
            if (!File.Exists(pin)) File.Copy(path, pin);
            if (SelectionArchive.Digest(pin) != digest) throw new InvalidDataException("Snapshot changed during pin.");
            plan.Runs.Add(new RunPolicy { Snapshot = pin, Sha256 = digest, Label = run.Id, BaseModel = string.Join(", ", run.BaseModels ?? []) });
        }
        if (plan.Runs.Count == 0) throw new InvalidDataException("Choose at least one snapshot.");
        return plan;
    }

    internal List<ReleaseInput> Resolve()
    {
        if (string.IsNullOrWhiteSpace(Output) || !Path.IsPathFullyQualified(Output) || !Regex.IsMatch(Prefix, @"\A[A-Za-z0-9][A-Za-z0-9._-]*\z"))
            throw new InvalidDataException("Use an absolute output directory and a portable filename prefix.");
        var inputs = new List<ReleaseInput>();
        foreach (var policy in Runs)
        {
            if (!RunPolicy.ValidTag(policy.FilenameTag)) throw new InvalidDataException("Use a portable filename_tag or leave it empty.");
            var bytes = File.ReadAllBytes(policy.Snapshot);
            if (Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes)) != policy.Sha256)
                throw new InvalidDataException("Pinned snapshot changed. Generate a new plan explicitly.");
            var run = JsonSerializer.Deserialize<SavedRun>(bytes) ?? throw new InvalidDataException("Missing pinned selection.");
            if (run.Version != 1) throw new InvalidDataException("Unknown snapshot version.");
            if (run.Measurements == null) Console.Error.WriteLine($"Selection {run.Id} predates chart capture. Use publication --recover for a complete scientific chart.");
            foreach (var row in run.Rows.Where(r => !SelectionArchive.Native(r.Key)))
            {
                string id = row.Id(run.Id);
                string action = Actions.GetValueOrDefault(id) ?? (!row.Curated ? "recipe" : row.Pure ? policy.Provider : policy.Default);
                if (action is not ("build" or "link" or "recipe" or "exclude"))
                    throw new InvalidDataException($"Invalid action for {id}: {action}");
                var problem = action switch
                {
                    "link" when row.Map == null => "Missing effective recipe. Recover the metadata or exclude.",
                    "link" when !row.CanLink => "No pinned pure provider counterpart. Choose build or recipe.",
                    "build" or "recipe" when row.Map == null || !run.Recipes.ContainsKey(row.Map) =>
                        "Missing effective recipe. Recover inventory metadata or explicitly exclude.",
                    "build" when row.MetadataIssue != null => row.MetadataIssue,
                    _ => null
                };
                inputs.Add(new(policy, run, row, id, action, problem));
            }
        }
        if (inputs.Count == 0 || inputs.Select(x => x.Id).Distinct().Count() != inputs.Count ||
            Actions.Keys.Except(inputs.Select(x => x.Id)).Any())
            throw new InvalidDataException("Empty selection, duplicate ID or unknown edit.");
        return inputs;
    }
}

internal sealed class RunPolicy
{
    public string Snapshot { get; set; } = "";
    public string Sha256 { get; set; } = "";
    public string BaseModel { get; set; } = "";
    internal string[] SourceRepos()
    {
        var ids = BaseModel.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (ids.Any(id => !Regex.IsMatch(id, @"\A[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*\z")))
            throw new InvalidDataException("Use owner/repo in base_model or clear it for an unknown source.");
        return ids.Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
    }
    public string FilenameTag { get; set; } = "";
    internal static bool ValidTag(string tag) => Regex.IsMatch(tag, @"\A(?:[A-Za-z0-9][A-Za-z0-9._-]*)?\z");
    public string Label { get; set; } = "";
    public string Link { get; set; } = "";
    public string Credit { get; set; } = "";
    public string Default { get; set; } = "build";
    public string Provider { get; set; } = "build";
    public Dictionary<string, double> Anchors { get; set; } = new();
}

internal sealed record ReleaseInput(RunPolicy Policy, SavedRun Run, Choice Row, string Id, string Action, string? Problem);
internal sealed record PublishedRow(string Id, string Run, string Name, string Band, string Explanation, string Action,
    string Manifest, string Sha256, long? BuiltBytes = null, string? ArtifactSha256 = null, string FilenameTag = "", string[]? UpstreamUrls = null, string[]? ScoredEncodings = null, string[]? BaseModels = null);
internal sealed record ReleaseIndex(int Version, string Title, PublishedRow[] Items, string? Card = null, string? CardSha256 = null, string[]? Distribution = null, Dictionary<string,string>? Assets = null);
internal sealed record ReleaseEntry(ReleaseInput Input, PublishedRow Item)
{
    internal required string ShortName { get; init; }
    internal required string ProviderToken { get; init; }
}

internal static class ReleaseNames
{
    internal static ReleaseEntry[] Assign(PublicationPlan plan)
    {
        var inputs = plan.Resolve();
        var anchors = plan.Runs.SelectMany(r => r.Anchors).Distinct().OrderBy(x => x.Key, StringComparer.Ordinal).ToArray();
        if (anchors.Any(a => a.Value <= 0 || a.Value > long.MaxValue / 1e9 || !double.IsFinite(a.Value) || !Regex.IsMatch(a.Key, @"\A[A-Za-z0-9_]+\z")) ||
           anchors.DistinctBy(a => a.Key).Count() != anchors.Length)
            throw new InvalidDataException("Use one shared set of positive, nonconflicting band anchors.");
        var rows = Assign(plan.Prefix, inputs, anchors);
        if (plan.ShareEquivalentBuilds)
        {
            foreach (var group in Equivalent(rows))
            {
                var canonical = group.OrderBy(x => x.Item.Name, StringComparer.Ordinal).First();
                foreach (var entry in group)
                    rows[Array.IndexOf(rows, entry)] = entry with { Item = entry.Item with { Name = canonical.Item.Name } };
            }
        }
        return rows;
    }

    // Keep scientific observations distinct even when two requests can share a physical file.
    internal static IEnumerable<IEnumerable<ReleaseEntry>> Equivalent(IEnumerable<ReleaseEntry> entries) =>
        entries.Where(e => e.Item.Action == "build" && e.Input.Row is { Map: not null, MetadataIssue: null }
                && (e.Input.Row.Header != null || e.Input.Row.HeaderState == "none"))
            .GroupBy(e => (e.Input.Run.Source, e.Input.Row.Map, e.Input.Row.Header, e.Input.Row.HeaderState,
                e.Item.FilenameTag, e.Item.Band, e.Input.Row.Provider, e.Input.Row.Pure, e.Input.Row.Encoder))
            .Where(g => g.Select(e => e.Item.Run).Distinct().Count() == g.Count() && g.Count() > 1);

    internal static ReleaseEntry[] Assign(string modelPrefix, List<ReleaseInput> inputs, KeyValuePair<string, double>[] anchors)
    {
        var bands = PublicationBands.Classify(inputs, anchors);
        var classified = inputs.Select((x, position) => (x, position, band: bands[x.Id].Band, explanation: bands[x.Id].Reason, provider: bands[x.Id].Provider));
        // Rank before decorating. Build and recipe share one namespace, even across runs.
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var result = new Dictionary<string, ReleaseEntry>();
        foreach (var group in classified.GroupBy(c => (c.provider + "/" + c.band).ToUpperInvariant()))
        {
            var local = group.Where(c => c.x.Action is "build" or "recipe").ToArray();
            int rank = 0;
            foreach (var (x, _, band, explanation, provider) in group.OrderBy(c => c.x.Run.Source, StringComparer.Ordinal)
                .ThenBy(c => c.x.Row.Map, StringComparer.Ordinal).ThenBy(c => c.x.Row.Header, StringComparer.Ordinal)
                .ThenBy(c => c.x.Row.Key, StringComparer.Ordinal).ThenBy(c => c.position))
            {
                bool retained = x.Action is "build" or "recipe";
                string variant = retained ? (provider == "MQ" || local.Length > 1 ? "-" + Letters(++rank) : "") : "-" + x.Id;
                string tag = x.Action == "link" ? "" : x.Policy.FilenameTag;
                string encoding = x.Action == "link" ? PublicationBands.Conventional(x) ?? band : band;
                string suffix = $"{provider}{(retained ? variant : "")}-{encoding}";
                string shortName = x.Policy.FilenameTag.Length == 0 ? suffix : $"{x.Policy.FilenameTag}-{suffix}";
                string name = retained ? $"{modelPrefix}-{shortName}.gguf" :
                    $"{modelPrefix}-{(tag.Length == 0 ? "" : tag + "-")}{provider}{variant}-{band}.gguf";
                if (name.Length > 240 || !names.Add(name))
                    throw new InvalidDataException($"Ambiguous or overlong filename {name}. Edit the campaign tags or prefix.");
                result.Add(x.Id, new(x, new(x.Id, x.Run.Id, name, band, explanation, x.Action,
                    $"recipes/{x.Run.Id}/{x.Id}.json", "", FilenameTag: tag, ScoredEncodings: bands[x.Id].Types, BaseModels: x.Policy.SourceRepos(), UpstreamUrls: x.Action == "link" ? x.Row.Donor?.Links : null))
                { ShortName = shortName, ProviderToken = provider.Split('-')[0] });
            }
        }
        return inputs.Select(x => result[x.Id]).ToArray();
    }

    internal static Dictionary<string, FinalArtifactName> ForApproval(SavedRun run, string prefix)
    {
        var policy = new RunPolicy();
        var inputs = run.Rows.Where(r => !SelectionArchive.Native(r.Key))
            .Select(r => new ReleaseInput(policy, run, r, r.Id(run.Id), r.Curated ? "build" : "recipe", null)).ToList();
        return Assign(prefix, inputs, []).Where(e => e.Item.ScoredEncodings?.Length > 0)
            .ToDictionary(e => e.Input.Row.Key, e => new FinalArtifactName
            {
                FileName = e.Item.Name,
                DisplayName = Path.GetFileNameWithoutExtension(e.Item.Name),
                ShortDisplayName = e.ShortName,
                ProviderToken = e.ProviderToken,
                QuantFamilyOrBaseline = e.Item.Band
            });
    }

    internal static string Letters(int rank)
    {
        string suffix = "";
        while (rank > 0) { rank--; suffix = (char)('A' + rank % 26) + suffix; rank /= 26; }
        return suffix;
    }
}
