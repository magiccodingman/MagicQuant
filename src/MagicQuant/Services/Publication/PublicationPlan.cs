using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Tomlyn;

namespace MagicQuant.Services;

internal sealed class PublicationPlan
{
    public string Title { get; set; } = "MagicQuant selection";
    public string Heading { get; set; } = "MagicQuant selection";
    public string Prefix { get; set; } = "Model";
    public string Output { get; set; } = "";
    public string Credits { get; set; } = "";
    public string Metadata { get; set; } = "";
    public string Repository { get; set; } = "";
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
                # Paths are local. Use a fresh explicit output directory.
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
            plan.Runs.Add(new RunPolicy { Snapshot = pin, Sha256 = digest, Label = run.Id });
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
            var bytes = File.ReadAllBytes(policy.Snapshot);
            if (Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes)) != policy.Sha256)
                throw new InvalidDataException("Pinned snapshot changed. Generate a new plan explicitly.");
            var run = JsonSerializer.Deserialize<SavedRun>(bytes) ?? throw new InvalidDataException("Missing pinned selection.");
            if (run.Version != 1) throw new InvalidDataException("Unknown snapshot version.");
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
    public string Label { get; set; } = "";
    public string Link { get; set; } = "";
    public string Credit { get; set; } = "";
    public string Default { get; set; } = "build";
    public string Provider { get; set; } = "build";
    public Dictionary<string, double> Anchors { get; set; } = new();
}

internal sealed record ReleaseInput(RunPolicy Policy, SavedRun Run, Choice Row, string Id, string Action, string? Problem);
internal sealed record PublishedRow(string Id, string Run, string Name, string Band, string Explanation, string Action,
    string Manifest, string Sha256, long? BuiltBytes = null, string? ArtifactSha256 = null);
internal sealed record ReleaseIndex(int Version, string Title, PublishedRow[] Items);
internal sealed record ReleaseEntry(ReleaseInput Input, PublishedRow Item);

internal static class ReleaseNames
{
    internal static ReleaseEntry[] Assign(PublicationPlan plan)
    {
        var inputs = plan.Resolve();
        var anchors = plan.Runs.SelectMany(r => r.Anchors).Distinct().OrderBy(x => x.Key, StringComparer.Ordinal).ToArray();
        if (anchors.Any(a => a.Value <= 0 || !double.IsFinite(a.Value) || !Regex.IsMatch(a.Key, @"\A[A-Za-z0-9_]+\z")) ||
           anchors.DistinctBy(a => a.Key).Count() != anchors.Length)
            throw new InvalidDataException("Use one shared set of positive, nonconflicting band anchors.");
        // Provisional display adapter until the independent naming implementation lands.
        return inputs.Select(x =>
        {
            string band = "Mixed", explanation = "No comparable scored size anchor";
            if (anchors.Length > 0 && x.Row.Trunk is long trunk)
            {
                var closest = anchors.MinBy(a => Math.Abs(a.Value - trunk / 1e9));
                band = closest.Key;
                explanation = $"Nearest scored anchor {closest.Value.ToString(CultureInfo.InvariantCulture)} GB, size only";
            }
            var provider = x.Row.Pure ? Regex.Replace(x.Row.Provider, "[^A-Za-z0-9]", "") : "MQ";
            string name = $"{plan.Prefix}-{provider}-{x.Id}-{band}.gguf";
            return new ReleaseEntry(x, new(x.Id, x.Run.Id, name, band, explanation, x.Action,
                $"recipes/{x.Run.Id}/{x.Id}.json", ""));
        }).ToArray();
    }
}
