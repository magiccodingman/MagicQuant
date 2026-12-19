using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MQ.DB;

namespace MagicQuant.Services;

internal static class ReleaseWriter
{
    internal const string Index = "magicquant-release.json";
    private static string Header(SavedRun run, string sha) =>
        Path.Combine(run.Root!, "DerivedEvidence", "headers", sha + ".gguf");

    internal static string? Problem(ReleaseEntry e, string output)
    {
        if (e.Input.Problem != null) return e.Input.Problem;
        if (e.Item.Action != "build") return null;
        var r = e.Input.Run;
        if (Previous(e, output) != null) return null;
        if (!File.Exists(r.Inventory)) return "Missing tensor-inventory.sqlite";
        if (!Directory.Exists(r.Runtime)) return "Missing prepared Python runtime";
        if (e.Input.Row.Header is string h && (r.Root == null || !File.Exists(Header(r, h))))
            return $"Missing retained metadata header {h}";
        return null;
    }

    private static BuildProof? Previous(ReleaseEntry e, string output)
    {
        string path = Path.Combine(output, e.Item.Name);
        string proof = path + ".mq.json";
        if (!File.Exists(path) || !File.Exists(proof)) return null;
        var receipt = JsonSerializer.Deserialize<BuildProof>(File.ReadAllBytes(proof));
        if (receipt == null || receipt.Row.Id != e.Item.Id || receipt.Row.Name != e.Item.Name ||
            receipt.Map != e.Input.Row.Map || receipt.Header != e.Input.Row.Header ||
            receipt.Row.BuiltBytes != new FileInfo(path).Length ||
            receipt.Stamp != File.GetLastWriteTimeUtc(path).Ticks) return null;
        return receipt;
    }

    internal static WriteItem Preview(ReleaseEntry e, string output)
    {
        var i = e.Input;
        var action = e.Item.Action;
        if (action == "build" && File.Exists(Path.Combine(output, e.Item.Name)))
            action = Previous(e, output) != null ? "present" : "replace";
        return new(i.Id, action == "link" && i.Row.CanLink ? string.Join(" ", i.Row.Donor!.Links) : e.Item.Name, i.Policy.Label, action, i.Row.Bytes);
    }

    private sealed record BuildProof(PublishedRow Row, string? Map, string? Header, long Stamp, string? LinuxStamp);

    internal static TensorRecipe Check(SavedRun run, Choice row)
    {
        if (row.Map == null || !run.Recipes.TryGetValue(row.Map, out var recipe) ||
            recipe.PrimarySourceSha256 != run.Source || recipe.Entries.Count == 0 ||
            recipe.Entries.Select(t => t.TensorName).Distinct().Count() != recipe.Entries.Count ||
            recipe.Entries.Any(t => run.Frozen.Contains(t.TensorName) && t.BackingSourceSha256 != run.Source) ||
            TensorInventoryStore.IdentifyRecipe(recipe.DirectorySha256, recipe.Entries) != row.Map ||
            recipe.Sha256 != row.Map || SelectionArchive.Native(row.Key) ||
            !recipe.Entries.Any(t => t.BackingSourceSha256 != run.Source) ||
            run.Frozen.Except(row.Originals ?? []).Any())
            throw new InvalidDataException("Missing, native or incompatible recipe.");
        return recipe;
    }

    private static async Task<PublishedRow> Build(ReleaseEntry entry, string output, CancellationToken ct)
    {
        var (input, item) = entry;
        var run = input.Run;
        var recipe = Check(run, input.Row);
        string file = Path.Combine(output, item.Name);
        if (Previous(entry, output) is { } prior)
        {
            bool stamped = prior.LinuxStamp != null &&
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(file, ct) == prior.LinuxStamp;
            if (!stamped && await BenchmarkEvidenceService.HashGraphInputAsync(file, ct) != prior.Row.ArtifactSha256)
                throw new InvalidDataException("Existing artifact changed. Preview in a fresh directory.");
            return item with { BuiltBytes = prior.Row.BuiltBytes, ArtifactSha256 = prior.Row.ArtifactSha256 };
        }
        var inventory = new TensorInventoryStore(run.Inventory!);
        if (inventory.ReadRecipe(recipe.Sha256) == null)
        {
            // An MTP-aligned stage can have a projected ID without a stored map.
            var composed = inventory.ComposeRecipe(run.Source,
                recipe.Entries.Where(t => t.BackingSourceSha256 != run.Source).ToDictionary(t => t.TensorName, t => t.BackingSourceSha256),
                run.Frozen.ToHashSet(), allowQwen4NativeSingletons: true);
            if (composed.Sha256 != recipe.Sha256) throw new InvalidDataException("Recovered tensor map changed.");
        }
        var writer = new TensorRecipeExporter(new PythonManager(run.Runtime!), inventory);
        NativeTensorMetadata? header = null;
        if (input.Row.Header is string sha)
        {
            var path = Header(run, sha);
            if (await BenchmarkEvidenceService.HashGraphInputAsync(path, ct) != sha) throw new InvalidDataException("Changed header.");
            header = new(path, sha);
        }
        using var claim = await ScratchDeviceWriterLease.AcquireAsync(output, ct);
        string temp = Path.Combine(output, Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            var built = (await writer.WriteAsync(recipe, temp, output, false, ct, nativeMetadata: header)).Artifact;
            File.Move(temp, file, true);
            var row = item with { BuiltBytes = built.Length, ArtifactSha256 = built.Sha256 };
            await BenchmarkEvidenceService.AtomicWriteAsync(file + ".mq.json",
                new BuildProof(row, input.Row.Map, input.Row.Header, File.GetLastWriteTimeUtc(file).Ticks,
                    await BenchmarkEvidenceService.ReadLinuxFileStampAsync(file, ct)), ct);
            return row;
        }
        finally { File.Delete(temp); }
    }

    internal static async Task Write(PublicationPlan plan, ReleaseEntry[] entries, CancellationToken ct)
    {
        if (entries.Any(x => Problem(x, plan.Output) != null) || entries.All(e => e.Item.Action == "exclude"))
            throw new InvalidDataException("Resolve preview issues or select a recipe before writing.");
        _ = ReleaseCard.Render(plan, entries);
        var published = new List<ReleaseEntry>();
        foreach (var e in entries.Where(x => x.Item.Action != "exclude" && x.Input.Row.Map != null))
            Check(e.Input.Run, e.Input.Row);
        if (Directory.Exists(plan.Output))
        {
            var local = entries.Where(x => x.Item.Action == "build").Select(x => x.Item.Name).ToHashSet(StringComparer.Ordinal);
            if (Directory.EnumerateFiles(plan.Output, "*.gguf").Any(path => !local.Contains(Path.GetFileName(path))))
                throw new IOException("Destination contains other GGUFs. Choose a fresh output folder.");
        }
        foreach (var entry in entries.Where(e => e.Item.Action != "exclude"))
        {
            var (input, item) = entry;
            string file = Path.Combine(plan.Output, item.Manifest);
            var recipes = new Dictionary<string, TensorRecipe>();
            if (input.Row.Map is string id) recipes[id] = Check(input.Run, input.Row);
            var saved = input.Run.Public() with { Rows = [input.Row], Recipes = recipes, BaseModels = item.BaseModels, PublicationName = item.Name, FilenameTag = item.FilenameTag };
            await SelectionArchive.Save(file, saved, ct);
            var final = item.Action == "build" ? await Build(entry, plan.Output, ct) : item;
            published.Add(new(input, final with { Sha256 = SelectionArchive.Digest(file) }));
        }
        await File.WriteAllTextAsync(Path.Combine(plan.Output, "README.md"), ReleaseCard.Render(plan, published), ct);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(plan.Output, Index),
            new ReleaseIndex(1, plan.Title, published.Select(x => x.Item).ToArray()), ct);
    }

    internal static async Task<string?> ResolveCalibrationAsync(string? expected, string? path, string? configured, CancellationToken ct)
    {
        if (expected == null) return null;
        if (!File.Exists(path) || !string.Equals(expected, configured, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Supply the matching imatrix and SHA-256 for fresh encoding.");
        var actual = await BenchmarkEvidenceService.HashGraphInputAsync(path, ct);
        if (!string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Calibration payload differs from the selected campaign.");
        return actual;
    }

    internal static async Task Clone(SavedRun run, string output, string name, string config, CancellationToken ct)
    {
        var row = run.Rows.Single();
        var recipe = Check(run, row);
        var loaded = MagicQuantYamlLoader.Read([new CliArg { Name = "config", Value = config }]);
        var cfg = loaded.Settings;
        if (cfg.Source.GgufPath is not string source || !File.Exists(source) ||
            await BenchmarkEvidenceService.HashGraphInputAsync(source, ct) != run.Source)
            throw new InvalidDataException("Supply the matching original source GGUF.");
        cfg.Source.FreezeTensorNames = cfg.Source.FreezeTensorNames.Union(run.Frozen).ToList();
        cfg.Source.FreezeFormats = cfg.Source.FreezeFormats.Union(run.Formats).ToList();
        MagicQuantYamlLoader.Apply(loaded);
        Cache.ModelDirectory = cfg.Paths.ModelDir ?? Path.GetDirectoryName(source);
        Cache.ModelMagicQuantDirectory = Path.Combine(Cache.ModelDirectory!, "MagicQuant");
        ModelRuntimePathService.InitializeForCurrentModel();
        Cache.CurrentModelId = run.Source;
        Cache.OutputDirectory = output;
        Directory.CreateDirectory(output);
        if (cfg.Source.TensorInventoryDirectory is string inventoryRoot)
        {
            string db = Path.Combine(inventoryRoot, "tensor-inventory.sqlite");
            if (File.Exists(db))
            {
                // A local index may already have the exact graph. Only reuse a
                // source-bound map, and never use inventory paths from public JSON.
                var store = new TensorInventoryStore(db);
                var retained = store.ReadRecipe(recipe.Sha256);
                if (retained?.PrimarySourceSha256 == run.Source && row.Header == null &&
                   cfg.Source.FreezeTensorNames.All(n => row.Originals?.Contains(n) == true) &&
                   cfg.Source.FreezeFormats.All(f => run.Formats.Contains(f)) &&
                   (!cfg.Source.StrictExternalFreezeFormats || row.Replay == null))
                {
                    await new TensorRecipeExporter(new PythonManager(Cache.MagicQuantDirectory!), store)
                        .ExportAsync(recipe.Sha256, Path.Combine(output, name), output, ct);
                    return;
                }
            }
        }
        // A complete retained graph never needs calibration. Verify only inputs
        // used by the fresh encoder, after approval, with the normal stamped hash.
        Cache.ActiveImatrixIdentityHash = await ResolveCalibrationAsync(run.Matrix, cfg.Imatrix.RequiredExistingPath,
            cfg.Imatrix.RequiredExistingSha256, ct);
        Cache.IsImatrixAvailable = Cache.UseImatrix = run.Matrix != null;
        Cache.ActiveImatrixPath = run.Matrix == null ? null : cfg.Imatrix.RequiredExistingPath;
        RuntimeSearchSpace.SetImatrixAvailability(run.Matrix != null);
        var python = new PythonManager(Cache.MagicQuantDirectory!);
        var service = new QuantizationService(new BenchmarkService(python));
        string file = Path.Combine(output, name);
        if (File.Exists(file)) throw new IOException("Choose an empty destination for this clone.");
        string staging = Path.Combine(output, $".{Guid.NewGuid():N}.gguf");
        try
        {
            var types = recipe.Entries.ToDictionary(t => t.TensorName, t => t.Type);
            var built = await new CloneManifestTensorMapBuildService(service, new ImatrixService())
                .BuildAsync(types, staging, row.Base ?? "Q8_0", false, ct: ct, competitiveReplay: row.Replay, originalNames: row.Originals);
            if (NativeTensorPolicyPlanner.FindDifferences(types, built.ResolvedTensorTypes).Length != 0)
                throw new InvalidDataException("Cloned tensor assignments differ from the selected recipe.");
            File.Move(staging, file, false);
        }
        finally { File.Delete(staging); }
    }
}
