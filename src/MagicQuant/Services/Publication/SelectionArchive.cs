using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MagicQuant.Configuration;
using MagicQuant.Models;
using Microsoft.Data.Sqlite;
using MQ.DB;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record Donor(string Name, string Repo, string? Revision, string File, string[] Shards)
{
    public string[] Links => Revision is not { Length: 40 } || !Revision.All(Uri.IsHexDigit) ||
        string.IsNullOrWhiteSpace(File) || !System.Text.RegularExpressions.Regex.IsMatch(Repo, @"\A[\w.-]+/[\w.-]+\z") ||
        File.Contains("-of-", StringComparison.OrdinalIgnoreCase) && Shards.Length < 2 ? [] :
        (Shards.Length > 0 ? Shards : [File]).Select(path =>
            $"https://huggingface.co/{Repo}/resolve/{Uri.EscapeDataString(Revision)}/{string.Join("/", path.Split('/').Select(Uri.EscapeDataString))}").ToArray();
}

internal sealed record Choice(string Key, string Label, string Provider, string Family,
    bool Curated, bool Pure, long? Bytes, double? Kld, double? Ppl, string? Observation,
    string? Map = null, string? Header = null, string? Reference = null, Donor? Donor = null,
    long? Trunk = null, long? Component = null, long? Mtp = null, string? Encoder = null,
    int? Threads = null, string? Corpus = null, string? Evaluator = null, string? Base = null,
    string[]? Contributors = null, string[]? Originals = null, string? MetadataIssue = null, CompetitiveSourceReplay? Replay = null, string? Omission = null)
{
    public string Id(string run) => SelectionArchive.Hash(run + "/" + Key)[..24];
    public bool CanLink => Pure && Replay == null && !Label.EndsWith("-competitive", StringComparison.OrdinalIgnoreCase) &&
        Donor?.Links.Length > 0 && MetadataIssue == null;
    public string[] Missing => new Dictionary<string, bool>
    {
        ["effective recipe"] = Map == null,
        ["KLD reference"] = Reference == null,
        ["measurement ID"] = string.IsNullOrEmpty(Observation),
        ["size"] = Bytes is null or <= 0,
        ["KLD"] = Kld == null,
        ["PPL"] = Ppl == null,
        ["provider file/revision"] = Pure && !CanLink
    }.Where(k => k.Value).Select(k => k.Key).Concat(MetadataIssue == null ? [] : new[] { MetadataIssue }).ToArray();
}

internal sealed record SavedRun(string Campaign, string Source, string? Matrix, string? Revision,
    string? PplReference, double? NativePpl, string[] Frozen, string[] Formats, Donor[] Providers,
    Choice[] Rows, Dictionary<string, TensorRecipe> Recipes, string? Inventory, string? Runtime,
    string? Root, string? ConfigFile, int Version = 1, string? ModelId = null, string[]? ComponentNames = null, string[]? MtpNames = null, string? PublicationName = null, string? FilenameTag = null, string? SourceProfile = null, string[]? BaseModels = null)
{
    public string Id => SelectionArchive.Hash(Campaign + "/" + Source)[..16];
    public SavedRun Public() => this with { Inventory = null, Runtime = null, Root = null, ConfigFile = null };
}

internal static class SelectionArchive
{
    internal static string Hash(string value) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(value)));
    internal static string Digest(string path) => Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
    internal static SavedRun Load(string path) =>
        JsonSerializer.Deserialize<SavedRun>(File.ReadAllBytes(path)) is { Version: 1 } run
            ? run : throw new InvalidDataException("Unsupported selection version.");

    internal static Task Save(string path, SavedRun run, CancellationToken ct)
    {
        if (run.Rows.Length == 0 || run.Rows.Select(r => r.Key).Distinct().Count() != run.Rows.Length)
            throw new InvalidDataException("Empty or ambiguous snapshot. Previous selection preserved.");
        return BenchmarkEvidenceService.AtomicWriteAsync(Path.GetFullPath(path), run, ct);
    }

    internal static bool Native(string key) => key.Split(':') is { Length: 10 } parts &&
        byte.TryParse(parts[0], out var id) && BaselineQuants.IsNativeExactAlias(id) &&
        parts.Skip(1).All(x => x == "0");

    internal static async Task<SavedRun> Capture(IReadOnlyCollection<BenchmarkSnapshotRecord> finalists,
        IReadOnlyList<BenchmarkSnapshotRecord> frontier, BenchmarkSnapshotRecord? reference, CancellationToken ct)
    {
        var cfg = Config.Current;
        string root = Cache.ModelMagicQuantDirectory!;
        var curated = finalists.Select(x => x.CandidateIdentity).ToHashSet();
        var inputs = finalists.Concat(frontier).DistinctBy(x => x.CandidateIdentity)
            .Where(x => !x.IsNativeReference).ToArray();
        var rows = inputs.Select(x => new Choice(x.CandidateIdentity, x.DisplayName, x.ProviderName, x.BaselineFamily,
            curated.Contains(x.CandidateIdentity), x.IsExternalPureBaseline && !x.IsHybrid, checked((long)x.SizeBytes),
            x.Kld, x.Ppl, x.EvidenceIdentityHash, x.LocalMap?.Recipe, Omission: curated.Contains(x.CandidateIdentity) ? null :
                InactiveMtp.Carrier != null ? "spacing" : "local selection or spacing", Base: x.Quant.BaseQuant.QuantizeBaseArgumentName,
            Contributors: x.LocalMap?.Providers ?? x.Quant.Tensors.Select(t => t.CandidateBaseline?.CanonicalKey)
                .OfType<string>().Append(x.Quant.BaseQuant.CanonicalKey).Distinct().ToArray(),
            Originals: x.LocalMap?.Originals ?? MagicQuant.Helpers.OriginalGroups.Names(x.Quant).Concat(InactiveMtp.Names).Distinct().ToArray())).ToArray();
        var directories = inputs.Select(x => x.LocalMap?.Directory ??
            Path.Combine(root, "Benchmarks", QuantizationService.GetHybridName(x.Quant))).Distinct();
        var run = Resolve(Hash(Cache.CurrentModelId! + "|" + Path.GetFullPath(Cache.OutputDirectory!)), Cache.ActiveImatrixIdentityHash, typeof(SelectionArchive).Assembly
            .GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
            .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion,
            cfg, root, rows, reference?.EvidenceIdentityHash, reference?.Ppl, directories,
            InactiveMtp.Local?.Source, InactiveMtp.Names.ToHashSet(), Cache.CurrentModelId);
        string path = Path.Combine(root, "Selections", Hash(Path.GetFullPath(Cache.OutputDirectory!))[..16], "latest.selection.json");
        await Save(path, run, ct);
        Console.WriteLine($"Saved publication selection {path}");
        return run;
    }

    // Detached historical input: measured frontier v1, optionally overlaid with an incremental stage.
    internal static SavedRun Recover(string path, string campaign, MagicQuantYamlConfig cfg,
        string root, string? stagePath = null)
    {
        var data = JsonDocument.Parse(File.ReadAllBytes(path)).RootElement;
        if (data.GetProperty("schemaVersion").GetInt32() != 1) throw new InvalidDataException("Expected measured frontier v1.");
        string model = data.GetProperty("modelId").GetString()!;
        string? matrix = data.GetProperty("imatrixIdentity").GetString();
        var rows = new List<Choice>();
        double? nativePpl = null;
        string? pplId = null, revision = null, source = null;
        foreach (var m in data.GetProperty("measurements").EnumerateArray())
        {
            var x = m.GetProperty("observation");
            string key = Text(x, "key")!;
            if (Native(key))
            {
                if (key.StartsWith("250:")) { nativePpl = Number(x, "ppl"); pplId = Text(x, "evidenceIdentityHash"); }
                continue;
            }
            bool selected = m.GetProperty("inCuratedSelection").GetBoolean();
            if (!selected && !m.GetProperty("onUnspacedFrontier").GetBoolean()) continue;
            rows.Add(new(key, Text(x, "displayName") ?? key, Text(x, "provider") ?? "unknown",
                Text(x, "baselineFamily") ?? "", selected, false, Long(x, "sizeBytes"), Number(x, "kld"),
                Number(x, "ppl"), Text(x, "evidenceIdentityHash"), Base: Text(x, "quantizeBase"), Omission: selected ? null :
                m.TryGetProperty("inPreSpacingSelection",out var pre) && pre.GetBoolean() ? "spacing" : "local selection"));
        }
        long? mtp = null;
        var previousMaps = new Dictionary<string, string>();
        if (stagePath != null)
        {
            var stage = JsonDocument.Parse(File.ReadAllBytes(stagePath)).RootElement;
            if (Text(stage, "calibration") != matrix) throw new InvalidDataException("Stage calibration differs.");
            source = Text(stage, "source") ?? throw new InvalidDataException("Missing stage source.");
            revision = Text(stage, "revision");
            mtp = Long(stage, "Bytes");
            var known = rows.ToDictionary(x => x.Key);
            rows.Clear();
            foreach (var x in stage.GetProperty("frontier").EnumerateArray())
            {
                string key = Text(x, "CandidateIdentity")!;
                if (Native(key)) continue;
                known.TryGetValue(key, out var old);
                if (old != null && old.Observation != Text(x, "EvidenceIdentityHash"))
                    throw new InvalidDataException("Stage and control measurement IDs differ.");
                if (Text(x, "historicalMap") is string previous) previousMaps[key] = previous;
                rows.Add(new(key, Text(x, "DisplayName") ?? key, old?.Provider ?? "MagicQuant", old?.Family ?? "",
                    x.GetProperty("curated").GetBoolean(), false, Long(x, "SizeBytes"), Number(x, "Kld"), Number(x, "Ppl"),
                    Text(x, "EvidenceIdentityHash"), Text(x, "map"), Trunk: Long(x, "scoredBytes"),
                    Component: Long(stage, "component"), Mtp: mtp, Base: old?.Base));
            }
        }
        string bench = Path.Combine(root, "Benchmarks");
        var dirs = Directory.Exists(bench) ? Directory.EnumerateFiles(bench, "bench_metrics.json",
            new EnumerationOptions { RecurseSubdirectories = true, AttributesToSkip = FileAttributes.ReparsePoint })
            .Select(x => Path.GetDirectoryName(x)!) : [];
        return Resolve(campaign, matrix, revision, cfg, root, rows.ToArray(), pplId, nativePpl, dirs, source, [], model, previousMaps);
    }

    private static string? Text(JsonElement x, string field) => x.TryGetProperty(field, out var v) ? v.GetString() : null;
    private static long? Long(JsonElement x, string field) => x.TryGetProperty(field, out var v) && v.TryGetInt64(out var n) ? n : null;
    private static double? Number(JsonElement x, string field) => x.TryGetProperty(field, out var v) && v.TryGetDouble(out var n) ? n : null;

    internal static string[] SplitFiles(string file)
    {
        var match = System.Text.RegularExpressions.Regex.Match(file, @"-00001-of-(\d{5})\.gguf$");
        if (!match.Success || !int.TryParse(match.Groups[1].Value, out int count) || count > 1024) return [];
        return Enumerable.Range(1, count).Select(i => file.Replace("-00001-of-", $"-{i:00000}-of-")).ToArray();
    }

    // Read registration metadata only. Opening the normal DbContext here would run migrations.
    private static Dictionary<byte, Donor> Registry(MagicQuantYamlConfig cfg, Donor[] providers)
    {
        var result = new Dictionary<byte, Donor>();
        if (cfg.Paths.MagicQuantRoot is not string root) return result;
        string path = Path.Combine(root, "MagicQuant_SQLite.db");
        if (!File.Exists(path)) return result;
        using var db = new SqliteConnection(new SqliteConnectionStringBuilder
        { DataSource = path, Mode = SqliteOpenMode.ReadOnly, Pooling = false }.ToString());
        db.Open();
        using var cmd = db.CreateCommand();
        cmd.CommandText = "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='BaselineQuantDefinitions'";
        if (Convert.ToInt64(cmd.ExecuteScalar()) == 0) return result;
        cmd.CommandText = """
            SELECT RuntimeBaselineId,SourceRepository,SourceFileName FROM BaselineQuantDefinitions
            WHERE SourceRepository IS NOT NULL AND SourceFileName IS NOT NULL
            """;
        using var reader = cmd.ExecuteReader();
        var ambiguous = new HashSet<byte>();
        while (reader.Read())
        {
            var matches = providers.Where(x => x.Repo == reader.GetString(1) && x.File == reader.GetString(2)).ToArray();
            if (matches.Length != 1) continue;
            byte id = reader.GetByte(0);
            if (!result.TryAdd(id, matches[0]) && result[id] != matches[0]) ambiguous.Add(id);
        }
        foreach (var id in ambiguous) result.Remove(id);
        return result;
    }

    private static SavedRun Resolve(string campaign, string? matrix, string? revision, MagicQuantYamlConfig cfg, string root,
        Choice[] rows, string? pplId, double? ppl, IEnumerable<string> dirs, string? source, HashSet<string> inactive, string? model = null, Dictionary<string, string>? priorMaps = null)
    {
        var donors = cfg.Baselines.CustomRepositories.Where(r => r.Enabled).SelectMany(r => r.Includes
            .Where(i => i.FileName != null).Select(i => new Donor(i.DisplayName ?? i.FileName!, r.RepoId, r.Revision, i.FileName!, i.ShardFiles.Count > 0 ? i.ShardFiles.ToArray() : SplitFiles(i.FileName!)))).ToArray();
        var specs = cfg.Baselines.ResolvedCustomBaselines;
        var registered = specs.Count == 0 ? Registry(cfg, donors) : new Dictionary<byte, Donor>();
        foreach (var spec in specs)
            registered[spec.DynamicBaselineId] = new Donor(spec.DisplayName, spec.RepoId, spec.Revision, spec.SourceFileName,
                spec.ShardFiles.Count > 0 ? spec.ShardFiles.ToArray() : SplitFiles(spec.SourceFileName));
        var wanted = rows.Select(x => x.Observation).OfType<string>().ToHashSet();
        var proofs = new Dictionary<string, (BenchmarkEvidenceManifest Evidence, string Directory)>();
        foreach (string directory in dirs)
        {
            string file = Path.Combine(directory, "bench_metrics.json");
            bool local = !File.Exists(file);
            if (local) file = Path.Combine(directory,"map-observation.json");
            if (!File.Exists(file)) continue;
            try
            {
                using var json = JsonDocument.Parse(File.ReadAllBytes(file));
                var resultFile = (local ? json.RootElement.GetProperty("result") : json.RootElement).Deserialize<BenchmarkResult>();
                var evidence = resultFile?.Evidence;
                if (source != null && evidence?.SaveLogits == true && evidence.NativeSourceSha256 == source && pplId == null &&
                   resultFile!.Perplexity.TryGetValue("general", out var metrics) && metrics.Ppl > 0)
                {
                    pplId = evidence.IdentityHash;
                    ppl = metrics.Ppl;
                }
                if (evidence != null && wanted.Contains(evidence.IdentityHash))
                    proofs.TryAdd(evidence.IdentityHash, (evidence, directory));
            }
            catch (JsonException) { /* A partial receipt cannot authorize a build. */ }
        }
        var sources = proofs.Values.Select(p => p.Evidence.NativeSourceSha256).Where(s => s.Length == 64).Distinct().ToArray();
        if (source == null && sources.Length == 1) source = sources[0];
        if (pplId == null && source != null && Directory.Exists(Path.Combine(root, "Benchmarks")))
        {
            foreach (string precision in new[] { "BF16", "F16", "F32" })
            {
                string path = Path.Combine(root, "Benchmarks", precision, "bench_metrics.json");
                if (!File.Exists(path)) continue;
                var control = JsonSerializer.Deserialize<BenchmarkResult>(File.ReadAllBytes(path));
                if (control?.Evidence is { SaveLogits: true } nativeProof && nativeProof.NativeSourceSha256 == source &&
                   control.Perplexity.TryGetValue("general", out var nativeMetrics) && nativeMetrics.Ppl > 0)
                {
                    pplId = nativeProof.IdentityHash;
                    ppl = nativeMetrics.Ppl;
                    break;
                }
            }
        }
        string? inventory = cfg.Source.TensorInventoryDirectory is string dir ? Path.Combine(dir, "tensor-inventory.sqlite") : null;
        using var db = File.Exists(inventory) ? new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = inventory,
            Mode = SqliteOpenMode.ReadOnly,
            Pooling = false
        }.ToString()) : null;
        db?.Open();
        using var tx = db?.BeginTransaction(deferred: true);
        var recipes = new Dictionary<string, TensorRecipe>();
        var native = new Dictionary<string, TensorRecipeEntry>();
        string? directoryId = null;
        if (db != null && source != null)
        {
            using var cmd = db.CreateCommand();
            cmd.Transaction = tx;
            cmd.CommandText = """
                SELECT t.name,p.ggml_type,p.shape,p.byte_count,p.sha,s.directory_sha
                FROM tensor t JOIN payload p ON t.payload_id=p.id JOIN source s ON s.sha=t.source_sha
                WHERE t.source_sha=$id
                """;
            cmd.Parameters.AddWithValue("$id", source);
            using var reader = cmd.ExecuteReader();
            while (reader.Read())
            {
                string name = reader.GetString(0);
                native.Add(name, new(name, source, reader.GetString(1), reader.GetString(2), reader.GetInt64(3), reader.GetString(4)));
                directoryId = reader.GetString(5);
            }
        }
        var components = (cfg.Discovery.ExactSourceComponentTensorNames ?? []).ToHashSet();
        var frozen = cfg.Source.FreezeTensorNames.Concat(components).Distinct().ToArray();
        var result = new List<Choice>();
        var mtpNames = new HashSet<string>(inactive);
        foreach (var raw in rows)
        {
            var parts = raw.Key.Split(':');
            bool pureConfig = parts.Length == 10 && parts.Skip(1).All(p => p == "0");
            var ids = parts.Take(10).Select((x, i) => byte.TryParse(x, out var id) && id > 0 && i > 0 ?
                BaselineQuants.DecodeTensorConfigGroupSlotToBaselineId(id) : id).Distinct().ToArray();
            var donor = registered.GetValueOrDefault(ids[0]);
            var contributors = ids.Where(registered.ContainsKey).Select(id => registered[id].Repo + "/" + registered[id].File).ToArray();
            var row = raw with
            {
                Donor = donor,
                Pure = raw.Pure || (pureConfig && (donor != null ||
                    ids[0] >= BaselineQuants.FirstDynamicCustomBaselineId && ids[0] < 200)),
                Contributors = raw.Contributors ?? contributors
            };
            proofs.TryGetValue(raw.Observation ?? "", out var proof);
            var e = proof.Evidence;
            if (e != null)
            {
                var domain = e.Domains.GetValueOrDefault("general");
                row = row with
                {
                    Reference = domain?.ReferenceLogitsSha256,
                    Corpus = domain?.CorpusSha256,
                    Evaluator = e.EvaluatorHash,
                    Threads = e.QuantizerThreadCount
                };
                string file = Path.Combine(proof.Directory, GraphBenchmarkReceipt.FileName);
                if (File.Exists(file) && e.SelectedGraph != null)
                {
                    try
                    {
                        var receipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(File.ReadAllBytes(file));
                        if (receipt?.Bind(e, "general") == e.SelectedGraph)
                            row = row with
                            {
                                Header = receipt.Production?.NativeMetadataSha256,
                                Encoder = receipt.Production?.Invocation.Toolchain,
                                Map = row.Map ?? e.SelectedGraph.RecipeSha256
                            };
                        else row = row with { MetadataIssue = "graph receipt identity mismatch" };
                    }
                    catch (Exception ex) when (ex is JsonException or InvalidDataException)
                    { row = row with { MetadataIssue = "incompatible graph receipt" }; }
                }
            }
            TensorRecipe? recipe = null;
            if (db != null && row.Map != null) recipe = TensorInventoryStore.ReadRecipe(db, tx!, row.Map);
            if (recipe == null && db != null && e?.SelectedGraph is { } graph)
                recipe = TensorInventoryStore.ReadRecipe(db, tx!, graph.RecipeSha256);
            if (recipe == null && db != null && priorMaps?.GetValueOrDefault(raw.Key) is string historical)
                recipe = TensorInventoryStore.ReadRecipe(db, tx!, historical);
            if (recipe != null && e?.SelectedGraph is { } measured && recipe.Sha256 != measured.RecipeSha256)
            {
                var prior = TensorInventoryStore.ReadRecipe(db!, tx!, measured.RecipeSha256);
                if (prior == null || prior.Entries.Count != recipe.Entries.Count ||
                    prior.Entries.Zip(recipe.Entries).Any(pair => pair.First.TensorName != pair.Second.TensorName ||
                        pair.First.PayloadSha256 != pair.Second.PayloadSha256 &&
                        !inactive.Contains(pair.First.TensorName) &&
                        !(row.Mtp > 0 && source == "ab65e550e7364f891273ba032da1bd60298d2f87b744290434e79bb60cb8cd3a" &&
                          pair.First.TensorName.StartsWith("blk.40.", StringComparison.Ordinal))))
                    throw new InvalidDataException($"Unrelated measured and publication recipes for {raw.Key}.");
            }
            if (recipe == null || source == null || directoryId == null || recipe.Entries.Count != native.Count ||
                recipe.Entries.Any(t => !native.ContainsKey(t.TensorName)))
            {
                result.Add(row with { Map = null, MetadataIssue = row.MetadataIssue ?? "missing source or inventory recipe" });
                continue;
            }
            var mtp = inactive;
            if (mtp.Count == 0 && row.Mtp > 0 && source == "ab65e550e7364f891273ba032da1bd60298d2f87b744290434e79bb60cb8cd3a")
                mtp = native.Keys.Where(n => n.StartsWith("blk.40.", StringComparison.Ordinal)).ToHashSet();
            var entries = recipe.Entries.Select(t => mtp.Contains(t.TensorName) ||
                t.PayloadSha256 == native[t.TensorName].PayloadSha256 && t.Type == native[t.TensorName].Type &&
                t.Shape == native[t.TensorName].Shape ? native[t.TensorName] : t).ToArray();
            string id = TensorInventoryStore.IdentifyRecipe(directoryId, entries);
            bool migrated = recipe.PrimarySourceSha256 != source || e != null && e.NativeSourceSha256 != source;
            if (migrated && (e == null || MtpSourceMigration.For(source)?.Covers(e, e.EvaluatorHash) != true || mtp.Count == 0) ||
                row.Map != null && row.Map != id && row.Map != recipe.Sha256 ||
                row.Mtp > 0 && mtp.Sum(n => native[n].Length) != row.Mtp ||
                frozen.Any(n => !native.ContainsKey(n)) ||
                entries.Any(t => (frozen.Contains(t.TensorName) || cfg.Source.StrictExternalFreezeFormats &&
                    cfg.Source.FreezeFormats.Contains(native[t.TensorName].Type)) && native[t.TensorName].PayloadSha256 != t.PayloadSha256))
            {
                result.Add(row with { Map = null, MetadataIssue = "source, frozen payload or effective map mismatch" });
                continue;
            }
            if (entries.All(t => native[t.TensorName].PayloadSha256 == t.PayloadSha256)) continue;
            if(InactiveMtp.Carrier is {} carrier && carrier.Source==source)
                mtp=carrier.Native.Keys.ToHashSet();
            mtpNames.UnionWith(mtp);
            recipes[id] = new(id, source, directoryId, entries);
            long component = entries.Where(t => components.Contains(t.TensorName)).Sum(t => t.Length);
            long next = entries.Where(t => mtp.Contains(t.TensorName)).Sum(t => t.Length);
            var changed = entries.Where(t => cfg.Source.FreezeFormats.Contains(native[t.TensorName].Type) &&
                native[t.TensorName].Type != t.Type).ToDictionary(t => t.TensorName, t => new CompetitiveTensorLayout(
                    native[t.TensorName].Type, t.Type, t.Length));
            result.Add(row with
            {
                Map = id,
                Replay = changed.Count == 0 ? null :
                new CompetitiveSourceReplay(source, changed, row.Contributors is { Length: > 0 } ? row.Contributors : [row.Key]),
                Component = component,
                Mtp = next,
                Trunk = entries.Sum(t => t.Length) - component - next,
                Originals = entries.Where(t => native[t.TensorName].PayloadSha256 == t.PayloadSha256).Select(t => t.TensorName).ToArray(),
                Header = migrated || id != recipe.Sha256 ? null : row.Header
            });
        }
        string? profile = native.Values.Where(t => !components.Contains(t.TensorName) && !mtpNames.Contains(t.TensorName))
            .GroupBy(t => t.Type).OrderByDescending(g => g.Sum(t => t.Length)).ThenBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.Key).FirstOrDefault();
        return new(campaign, source ?? model ?? campaign, matrix, revision, pplId, ppl, frozen, cfg.Source.FreezeFormats.ToArray(),
            donors, result.ToArray(), recipes, inventory, cfg.Paths.MagicQuantRoot, root, null, ModelId: model ?? campaign, ComponentNames: components.ToArray(), MtpNames: mtpNames.ToArray(), SourceProfile: profile, BaseModels: BaseModelIds(cfg.Readme.Frontmatter.GetValueOrDefault("base_model")));
    }

    internal static string[] BaseModelIds(object? value)
    {
        IEnumerable<string> ids = value switch
        {
            string single => [single],
            IEnumerable<object> list => list.OfType<string>(),
            _ => []
        };
        return ids.Select(x => x.Trim()).Where(x => x.Length > 0).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
    }
}
