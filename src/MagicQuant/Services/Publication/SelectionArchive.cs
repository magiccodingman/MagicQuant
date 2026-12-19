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
        File.Contains("-of-", StringComparison.OrdinalIgnoreCase) &&
        (Shards.Length < 2 || !SelectionArchive.SplitFiles(File).SequenceEqual(Shards)) ||
        Shards.Length > 0 && (Shards[0] != File || Shards.Distinct().Count() != Shards.Length) ? [] :
        (Shards.Length > 0 ? Shards : [File]).Select(path =>
            $"https://huggingface.co/{Repo}/resolve/{Uri.EscapeDataString(Revision)}/{string.Join("/", path.Split('/').Select(Uri.EscapeDataString))}").ToArray();
}

internal sealed record Choice(string Key, string Label, string Provider, string Family,
    bool Curated, bool Pure, long? Bytes, double? Kld, double? Ppl, string? Observation,
    string? Map = null, string? Header = null, string? Reference = null, Donor? Donor = null,
    long? Trunk = null, long? Component = null, long? Mtp = null, string? Encoder = null,
    int? Threads = null, string? Corpus = null, string? Evaluator = null, string? Base = null,
    string[]? Contributors = null, string[]? Originals = null, string? MetadataIssue = null, CompetitiveSourceReplay? Replay = null, string? Omission = null, string HeaderState = "unknown", string? ScoreIssue = null, string? Origin = null, string? EvaluationContract = null)
{
    public string Id(string run) => SelectionArchive.Hash(run + "/" + Key)[..24];
    public bool CanLink => Pure && Replay == null && !Label.EndsWith("-competitive", StringComparison.OrdinalIgnoreCase) &&
        Donor?.Links.Length > 0 && ScoreIssue == null;
    public string[] Missing => new Dictionary<string, bool>
    {
        ["effective recipe"] = Map == null,
        ["header unknown (recipe replay only)"] = Header == null && HeaderState == "unknown",
        ["unclassified scored bytes"] = Trunk == null,
        ["KLD reference"] = Reference == null,
        ["measurement ID"] = string.IsNullOrEmpty(Observation),
        ["size"] = Bytes is null or <= 0,
        ["KLD"] = Kld == null,
        ["PPL"] = Ppl == null,
        ["provider file/revision"] = Pure && !CanLink
    }.Where(k => k.Value).Select(k => k.Key).Concat(ScoreIssue == null ? [] : new[] { ScoreIssue }).Concat(MetadataIssue == null ? [] : new[] { MetadataIssue }).ToArray();
}

internal sealed record SavedRun(string Campaign, string Source, string? Matrix, string? Revision,
    string? PplReference, double? NativePpl, string[] Frozen, string[] Formats, Donor[] Providers,
    Choice[] Rows, Dictionary<string, TensorRecipe> Recipes, string? Inventory, string? Runtime,
    string? Root, string? ConfigFile, int Version = 1, string? ModelId = null, string[]? ComponentNames = null, string[]? MtpNames = null, string? PublicationName = null, string? FilenameTag = null, string? SourceProfile = null, string[]? BaseModels = null, ChartSample[]? Measurements = null,
    string? CardLicense = null, string[]? CardTags = null, string? CardTitle = null)
{
    public string Id => SelectionArchive.Hash(Campaign + "/" + Source)[..16];
    public SavedRun Public() => this with { Measurements = null, Inventory = null, Runtime = null, Root = null, ConfigFile = null };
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
        IReadOnlyList<BenchmarkSnapshotRecord> frontier, BenchmarkSnapshotRecord? reference, CancellationToken ct, IEnumerable<BenchmarkSnapshotRecord>? measured = null)
    {
        var cfg = Config.Current;
        string root = Cache.ModelMagicQuantDirectory!;
        var curated = finalists.Select(x => x.CandidateIdentity).ToHashSet();
        var selected = finalists.Concat(frontier).Select(x => x.CandidateIdentity).ToHashSet();
        var inputs = finalists.Concat(frontier).Concat(measured ?? []).DistinctBy(x => x.CandidateIdentity)
            .Where(x => !x.IsNativeReference).ToArray();
        var rows = inputs.Select(x => new Choice(x.CandidateIdentity, x.DisplayName, x.ProviderName, x.BaselineFamily,
            curated.Contains(x.CandidateIdentity), x.IsExternalPureBaseline && !x.IsHybrid, checked((long)x.SizeBytes),
            x.Kld, x.Ppl, x.EvidenceIdentityHash, x.LocalMap?.Recipe, Omission: curated.Contains(x.CandidateIdentity) ? null :
                InactiveMtp.Carrier != null ? "spacing" : "local selection or spacing", Base: x.Quant.BaseQuant.QuantizeBaseArgumentName,
            Contributors: x.LocalMap?.Providers ?? x.Quant.Tensors.Select(t => t.CandidateBaseline?.CanonicalKey)
                .OfType<string>().Append(x.Quant.BaseQuant.CanonicalKey).Distinct().ToArray(),
            Originals: x.LocalMap?.Originals ?? MagicQuant.Helpers.OriginalGroups.Names(x.Quant).Concat(InactiveMtp.Names).Distinct().ToArray())).ToArray();
        var directories = inputs.Select(x => x.LocalMap?.Directory ??
            Path.Combine(root, "Benchmarks", QuantizationService.GetHybridName(x.Quant)))
            .Append(Path.Combine(root, "Benchmarks", (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString())).Distinct();
        var run = Resolve(Hash(Cache.CurrentModelId! + "|" + Path.GetFullPath(Cache.OutputDirectory!)), Cache.ActiveImatrixIdentityHash, typeof(SelectionArchive).Assembly
            .GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
            .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion,
            cfg, root, rows, reference?.EvidenceIdentityHash, reference?.Ppl, directories,
            InactiveMtp.Local?.Source, Cache.CurrentModelId);
        run = WithArchive(run, selected, cfg.Discovery.DisableOneBitSearch);
        string path = Path.Combine(root, "Selections", Hash(Path.GetFullPath(Cache.OutputDirectory!))[..16], "latest.selection.json");
        await Save(path, run, ct);
        Console.WriteLine($"Saved publication selection {path}");
        return run;
    }

    private static SavedRun WithArchive(SavedRun run, HashSet<string> selected, bool disableOneBit)
    {
        var rows = run.Rows.Where(r => selected.Contains(r.Key)).ToArray();
        var maps = rows.Select(r => r.Map).ToHashSet();
        return run with { Measurements = ChartSample.Capture(run, disableOneBit), Rows = rows,
            Recipes = run.Recipes.Where(p => maps.Contains(p.Key)).ToDictionary() };
    }

    // Detached historical input: measured frontier v1, optionally overlaid with an incremental stage.
    internal static SavedRun Recover(string path, string campaign, MagicQuantYamlConfig cfg,
        string root, string? stagePath = null, bool replay = false)
    {
        var bytes = File.ReadAllBytes(path);
        if (replay && cfg.Discovery.ResumeMeasuredFrontierSha256 is { Length: > 0 } pin &&
            !Convert.ToHexString(SHA256.HashData(bytes)).Equals(pin, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The selected control differs from the configured resume pin.");
        using var control = JsonDocument.Parse(bytes);
        var data = control.RootElement;
        if (data.GetProperty("schemaVersion").GetInt32() != 1) throw new InvalidDataException("Expected measured frontier v1.");
        string model = data.GetProperty("modelId").GetString()!;
        string? matrix = data.GetProperty("imatrixIdentity").GetString();
        if (cfg.Imatrix.RequiredExistingSha256 is { Length: > 0 } expected &&
            !string.Equals(expected, matrix, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Frontier calibration conflicts with the pinned imatrix.");
        var rows = new List<Choice>();
        string? evaluator = null;
        var seen = new HashSet<string>();
        var selection = new HashSet<string>();
        double? nativePpl = null;
        string? pplId = null, revision = null, source = null;
        foreach (var m in data.GetProperty("measurements").EnumerateArray())
        {
            var x = m.GetProperty("observation");
            string key = Text(x, "key")!;
            if (!seen.Add(key)) throw new InvalidDataException("Duplicate historical coordinate.");
            if (Native(key))
            {
                if (key.StartsWith("250:")) { nativePpl = Number(x, "ppl"); pplId = Text(x, "evidenceIdentityHash"); }
                continue;
            }
            bool selected = m.GetProperty("inCuratedSelection").GetBoolean();
            if (selected || m.GetProperty("onUnspacedFrontier").GetBoolean()) selection.Add(key);
            rows.Add(new(key, Text(x, "displayName") ?? key, Text(x, "provider") ?? "unknown",
                Text(x, "baselineFamily") ?? "", selected, false, Long(x, "sizeBytes"), Number(x, "kld"),
                Number(x, "ppl"), Text(x, "evidenceIdentityHash"), Base: Text(x, "quantizeBase"), Origin: "A1", Omission: selected ? null :
                m.TryGetProperty("inPreSpacingSelection",out var pre) && pre.GetBoolean() ? "spacing" : "local selection"));
        }
        long? mtp = null;
        var previousMaps = new Dictionary<string, string>();
        bool firstStage = true;
        foreach (string receipt in stagePath?.Split(',', StringSplitOptions.TrimEntries) ?? [])
        {
            using var stageDocument = JsonDocument.Parse(File.ReadAllBytes(receipt));
            var stage = stageDocument.RootElement;
            bool carrier = stage.TryGetProperty("ComponentBytes", out _);
            var selectedIds = carrier ? stage.GetProperty("curated").EnumerateArray().Select(v => v.GetString()).ToHashSet() : [];
            if (!firstStage && (evaluator != Text(stage,"Evaluator") || source != (Text(stage,"source") ?? Text(stage,"Source")) ||
                mtp != Long(stage,"Bytes"))) throw new InvalidDataException("Stage cohort mismatch.");
            evaluator = Text(stage, "Evaluator");
            if ((!carrier || stage.TryGetProperty("calibration", out _)) && Text(stage, "calibration") != matrix) throw new InvalidDataException("Stage calibration differs.");
            source = Text(stage, "source") ?? Text(stage, "Source") ?? throw new InvalidDataException("Missing stage source.");
            revision = Text(stage, "revision");
            mtp = Long(stage, "Bytes");
            if (replay && !carrier) throw new InvalidDataException("Completed replay needs a carrier stage.");
            if (firstStage && !replay) selection.Clear();
            var origins = new Dictionary<string,string>();
            if (stage.TryGetProperty("reports", out var reports))
                foreach (var r in reports.EnumerateArray())
                    if (Text(r,"Sha256") is string sha && Text(r,"stage") is string origin)
                        origins[sha] = origin;
            if (mtp > 0)
                for (int j = 0; j < rows.Count; j++) rows[j] = rows[j] with { Mtp = mtp };
            var known = rows.ToDictionary(x => x.Key);
            var points = stage.GetProperty("frontier").EnumerateArray().ToArray();
            if (!replay && firstStage)
                foreach (var point in points) selection.Add(Text(point,"CandidateIdentity")!);
            var extra = stage.TryGetProperty(carrier ? "additions" : "observations", out var list)
                ? list.EnumerateArray().ToArray() : [];
            foreach (var x in points.Concat(extra))
            {
                string key = Text(x, "CandidateIdentity")!;
                if (Native(key)) continue;
                known.TryGetValue(key, out var old);
                if (old != null && (old.Observation != Text(x, "EvidenceIdentityHash") ||
                    old.Kld != Number(x,"Kld") || old.Ppl != Number(x,"Ppl")))
                    throw new InvalidDataException("Stage and control measurement IDs or scores differ.");
                if (Text(x, "historicalMap") is string previous) previousMaps[key] = previous;
                if (old?.Map != null)
                {
                    if (old.Map != Text(x, "map") || old.Bytes != Long(x, "SizeBytes"))
                        throw new InvalidDataException("Conflicting stage recipe or size.");
                    continue;
                }
                var point = new Choice(key, Text(x,"DisplayName") ?? key, old?.Provider ?? Text(x,"ProviderName") ?? "MagicQuant",
                    old?.Family ?? "", carrier ? selectedIds.Contains(key) : x.GetProperty("curated").GetBoolean(),
                    old?.Pure ?? false, Long(x,"SizeBytes"), Number(x,"Kld"), Number(x,"Ppl"), Text(x,"EvidenceIdentityHash"),
                    Text(x,"map"), Trunk: Long(x,"scoredBytes"), Component: Long(stage,"component") ?? Long(stage,"ComponentBytes"),
                    Mtp: mtp, Base: old?.Base, Origin: old?.Origin ?? origins.GetValueOrDefault(Text(x,"map") ?? ""));
                if (old == null) rows.Add(point);
                else rows[rows.IndexOf(old)] = point;
                known[key] = point;
            }
            firstStage = false;
        }
        string bench = Path.Combine(root, "Benchmarks");
        var dirs = Directory.Exists(bench) ? Directory.EnumerateFiles(bench, "*.json",
            new EnumerationOptions { RecurseSubdirectories = true, AttributesToSkip = FileAttributes.ReparsePoint })
            .Where(x => Path.GetFileName(x) is "bench_metrics.json" or "map-observation.json")
            .Select(x => Path.GetDirectoryName(x)!).Distinct() : [];
        var recovered = Resolve(campaign, matrix, revision, cfg, root, rows.ToArray(), pplId, nativePpl, dirs, source, model, previousMaps, evaluator);
        if (!replay) return WithArchive(recovered, selection, cfg.Discovery.DisableOneBitSearch);
        return FrontierCuration.Replay(recovered, Config.SelectionMinimumNeighborGapFractionOfGlobalSpan) with
            { Measurements = ChartSample.Capture(recovered, cfg.Discovery.DisableOneBitSearch) };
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
            var match = matches.Length == 1 ? matches[0] :
                new Donor(reader.GetString(2), reader.GetString(1), null, reader.GetString(2), []);
            byte id = reader.GetByte(0);
            if (!result.TryAdd(id, match)) ambiguous.Add(id);
        }
        foreach (var id in ambiguous) result.Remove(id);
        return result;
    }

    private static SavedRun Resolve(string campaign, string? matrix, string? revision, MagicQuantYamlConfig cfg, string root,
        Choice[] rows, string? pplId, double? ppl, IEnumerable<string> dirs, string? source, string? model = null, Dictionary<string, string>? priorMaps = null, string? stageEvaluator = null)
    {
        bool historical = priorMaps != null;
        var donors = historical ? PublicationEvidence.Acquisitions(root).DistinctBy(d => string.Join("|", d.Links)).ToArray()
            : cfg.Baselines.CustomRepositories.Where(r => r.Enabled).SelectMany(r => r.Includes
            .Where(i => i.FileName != null).Select(i => new Donor(i.DisplayName ?? i.FileName!, r.RepoId, r.Revision, i.FileName!, i.ShardFiles.Count > 0 ? i.ShardFiles.ToArray() : SplitFiles(i.FileName!)))).ToArray();
        var coordinates = historical ? PublicationEvidence.Coordinates(cfg.Paths.MagicQuantRoot, model!, matrix) : null;
        var specs = cfg.Baselines.ResolvedCustomBaselines;
        var registered = historical || specs.Count == 0 ? Registry(cfg, donors) : new Dictionary<byte, Donor>();
        foreach (var spec in specs.Where(_ => !historical))
            registered[spec.DynamicBaselineId] = new Donor(spec.DisplayName, spec.RepoId, spec.Revision, spec.SourceFileName,
                spec.ShardFiles.Count > 0 ? spec.ShardFiles.ToArray() : SplitFiles(spec.SourceFileName));
        var wanted = rows.Select(x => x.Observation).OfType<string>().ToHashSet();
        if (pplId != null) wanted.Add(pplId);
        var proofs = new Dictionary<string, PublicationEvidence>();
        var conflicts = new HashSet<string>();
        foreach (string directory in dirs)
        {
            string file = Path.Combine(directory, "bench_metrics.json");
            bool local = !File.Exists(file);
            if (local) file = Path.Combine(directory,"map-observation.json");
            if (!File.Exists(file)) continue;
            try
            {
                using var json = JsonDocument.Parse(File.ReadAllBytes(file));
                var envelope = json.RootElement;
                if (local && !envelope.TryGetProperty("result", out envelope)) continue;
                var resultFile = envelope.Deserialize<BenchmarkResult>();
                var evidence = resultFile?.Evidence;
                if (evidence == null || !wanted.Contains(evidence.IdentityHash) || !PublicationEvidence.Intact(evidence)) continue;
                if (local && Text(json.RootElement, "source") != evidence.NativeSourceSha256) continue;
                var proof = new PublicationEvidence(resultFile!, directory,
                    local && json.RootElement.TryGetProperty("receipt", out var r) ? r.Clone() : null);
                if (proofs.TryGetValue(evidence.IdentityHash, out var prior))
                {
                    var a = prior.Result.Perplexity.GetValueOrDefault("general");
                    var b = proof.Result.Perplexity.GetValueOrDefault("general");
                    if (a?.Kld != b?.Kld || a?.Ppl != b?.Ppl || prior.Result.ModelSizeBytes != proof.Result.ModelSizeBytes)
                        conflicts.Add(evidence.IdentityHash);
                    if (prior.Embedded != null || File.Exists(Path.Combine(prior.Directory, GraphBenchmarkReceipt.FileName))) continue;
                }
                proofs[evidence.IdentityHash] = proof;
            }
            catch (JsonException) { /* A partial receipt cannot authorize a build. */ }
        }
        var sources = proofs.Values.Select(p => p.Evidence.NativeSourceSha256).Where(s => s.Length == 64).Distinct().ToArray();
        if (source == null && sources.Length == 1) source = sources[0];
        if (source == null && sources.Length == 2)
            source = sources.FirstOrDefault(s => MtpSourceMigration.For(s) is {} migration && sources.Contains(migration.Previous));
        BenchmarkEvidenceManifest? reference = null;
        if (pplId != null && proofs.TryGetValue(pplId, out var controlProof) && !conflicts.Contains(pplId) &&
            controlProof.Evidence.SaveLogits && (controlProof.Evidence.NativeSourceSha256 == source ||
                MtpSourceMigration.For(source)?.Covers(controlProof.Evidence, controlProof.Evidence.EvaluatorHash) == true) &&
            controlProof.Result.Perplexity.GetValueOrDefault("general") is { Ppl: > 0 } metric && metric.Ppl == ppl)
            reference = controlProof.Evidence;
        bool nativeConflict = pplId != null && reference == null;
        if (reference == null) { ppl = null; pplId = null; }
        if (!nativeConflict && pplId == null && source != null && Directory.Exists(Path.Combine(root, "Benchmarks")))
        {
            foreach (string precision in new[] { "BF16", "F16", "F32" })
            {
                string path = Path.Combine(root, "Benchmarks", precision, "bench_metrics.json");
                if (!File.Exists(path)) continue;
                var control = JsonSerializer.Deserialize<BenchmarkResult>(File.ReadAllBytes(path));
                if (control?.Evidence is { SaveLogits: true } nativeProof && nativeProof.NativeSourceSha256 == source && PublicationEvidence.Intact(nativeProof) &&
                   control.Perplexity.TryGetValue("general", out var nativeMetrics) && nativeMetrics.Ppl > 0)
                {
                    reference = nativeProof;
                    pplId = nativeProof.IdentityHash;
                    ppl = nativeMetrics.Ppl;
                    break;
                }
            }
        }
        string? logits = null;
        if (reference != null)
        {
            foreach (string precision in new[] { "BF16", "F16", "F32" })
            {
                string path = Path.Combine(root, "Benchmarks", precision, "logits", "kld_logits_general.evidence.json");
                if (!File.Exists(path)) continue;
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (Text(doc.RootElement, "DefinitionHash") == reference.Domains["general"].ReferenceDefinitionHash)
                    logits = Text(doc.RootElement, "LogitsSha256");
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
        var requested = (cfg.Discovery.ExactSourceComponentTensorNames ?? []).ToHashSet();
        var components = ModelResourceFootprint.ExpandComponentNames(requested, native.ContainsKey);
        var frozen = cfg.Source.FreezeTensorNames.Concat(components).Distinct().ToArray();
        var result = new List<Choice>();
        var mtpNames = new HashSet<string>();
        var lookup = new Dictionary<string, TensorRecipe?>();
        TensorRecipe? Lookup(string id) => lookup.TryGetValue(id, out var hit) ? hit :
            lookup[id] = TensorInventoryStore.ReadRecipe(db!, tx!, id);
        var masks = new Dictionary<string, HashSet<string>?>();
        bool campaignAnchor = rows.Any(r => r.Observation != null &&
            coordinates?.GetValueOrDefault(r.Observation)?.Contains(r.Key) == true &&
            proofs.TryGetValue(r.Observation, out var retained) && retained.Evidence.NativeSourceSha256 == source &&
            !conflicts.Contains(r.Observation));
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
            var e = proof?.Evidence;
            bool local = parts.Length == 11 && parts[10] == row.Map && row.Map != null;
            bool bound = !historical || (local
                ? e?.SelectedGraph?.RecipeSha256 == row.Map && proof?.Embedded != null &&
                    (cfg.Imatrix.RequiredExistingSha256 == matrix || stageEvaluator != null && campaignAnchor)
                : coordinates!.TryGetValue(raw.Observation ?? "", out var keys)
                    ? keys.Contains(raw.Key)
                    : Path.GetFileName(proof?.Directory) == raw.Label && cfg.Imatrix.RequiredExistingSha256 == matrix);
            if (proof == null || conflicts.Contains(raw.Observation!) || !bound)
                row = PublicationEvidence.Unresolved(row, "missing or incompatible observation, model or calibration");
            else
            {
                bool projected = (InactiveMtp.Current?.Source == source || raw.Mtp > 0) &&
                    MtpSourceMigration.For(source)?.Evaluator == e!.EvaluatorHash;
                row = proof.Bind(row, source, projected, stageEvaluator);
                if (logits != null && logits != row.Reference || reference != null && (reference.EvaluatorHash != e!.EvaluatorHash ||
                    reference.Domains["general"].CorpusSha256 != row.Corpus ||
                    reference.Domains["general"].ReferenceDefinitionHash != e.Domains["general"].ReferenceDefinitionHash))
                    row = PublicationEvidence.Unresolved(row, "reference or corpus differs from native control");
            }
            if (proof != null)
            {
                row = proof.Header(row);
                if (local && row.MetadataIssue != null)
                    row = PublicationEvidence.Unresolved(row, "incremental receipt does not bind the observation");
                if (historical && raw.Map != null && e?.SelectedGraph == null)
                    row = PublicationEvidence.Unresolved(row, "no observation for the specified map");
            }
            if (historical && local && bound && proof != null && row.ScoreIssue == null)
            {
                var path = Path.Combine(proof.Directory, "exact-map.json");
                if (File.Exists(path))
                {
                    using var metadata = JsonDocument.Parse(File.ReadAllBytes(path));
                    var doc = metadata.RootElement;
                    if (Text(doc,"IdentityHash") == row.Observation && doc.TryGetProperty("proof", out var localProof) &&
                        Text(localProof,"Source") == source && Text(localProof,"Recipe") == row.Map &&
                        localProof.TryGetProperty("Providers", out var tokens) && tokens.ValueKind == JsonValueKind.Array)
                        row = row with { Contributors = contributors.Concat(tokens.Deserialize<string[]>() ?? []).Distinct().ToArray() };
                }
            }
            if (historical && !bound) row = row with { Donor = null, Contributors = [] };
            if (proof == null && historical) row = row with { MetadataIssue = "unknown construction header" };
            if (e?.SelectedGraph != null) row = row with { Map = row.Map ?? e.SelectedGraph.RecipeSha256 };
            string evaluator = e?.EvaluatorHash ?? "";
            if (!masks.TryGetValue(evaluator, out var classification))
                masks[evaluator] = classification = ComponentMask(source, evaluator, native.Keys);
            if (!historical && source != null && InactiveMtp.WithoutNextNSource == source && e != null)
                classification = [];
            var mtp = classification ?? [];
            bool project = mtp.Count > 0 && (InactiveMtp.Current?.Source == source || raw.Mtp > 0)
                && MtpSourceMigration.For(source)?.Evaluator == e?.EvaluatorHash;
            TensorRecipe? recipe = null;
            if (db != null && row.Map != null) recipe = Lookup(row.Map);
            if (recipe == null && db != null && e?.SelectedGraph is { } graph)
                recipe = Lookup(graph.RecipeSha256);
            if (recipe == null && db != null && priorMaps?.GetValueOrDefault(raw.Key) is string previousRecipe)
                recipe = Lookup(previousRecipe);
            if (recipe != null && e?.SelectedGraph is { } measured && recipe.Sha256 != measured.RecipeSha256)
            {
                var prior = Lookup(measured.RecipeSha256);
                if (prior == null || prior.Entries.Count != recipe.Entries.Count ||
                    prior.Entries.Zip(recipe.Entries).Any(pair => pair.First.TensorName != pair.Second.TensorName ||
                        pair.First.PayloadSha256 != pair.Second.PayloadSha256 &&
                        !(project && mtp.Contains(pair.First.TensorName))))
                    throw new InvalidDataException($"Unrelated measured and publication recipes for {raw.Key}.");
            }
            if (recipe == null || source == null || directoryId == null || recipe.Entries.Count != native.Count ||
                recipe.Entries.Any(t => !native.ContainsKey(t.TensorName)))
            {
                result.Add(row with { Trunk = null, Mtp = null, Component = null, Map = null, MetadataIssue = row.MetadataIssue ?? "missing source or inventory recipe" });
                continue;
            }
            var entries = recipe.Entries.Select(t => project && mtp.Contains(t.TensorName) ||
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
                result.Add(row with { Trunk = null, Mtp = null, Component = null, Map = null, MetadataIssue = "source, frozen payload or effective map mismatch" });
                continue;
            }
            if (entries.All(t => native[t.TensorName].PayloadSha256 == t.PayloadSha256)) continue;
            if (project && e?.SelectedGraph is {} graphSize && row.Bytes != graphSize.ProjectedSerializedBytes +
                entries.Where(x => mtp.Contains(x.TensorName)).Sum(x => x.Length) -
                (recipe.Sha256 == graphSize.RecipeSha256 ? recipe : Lookup(graphSize.RecipeSha256)!)
                    .Entries.Where(x => mtp.Contains(x.TensorName)).Sum(x => x.Length))
                row = PublicationEvidence.Unresolved(row, "invalid deployment projection");
            mtpNames.UnionWith(mtp);
            recipes[id] = new(id, source, directoryId, entries);
            long component = entries.Where(t => components.Contains(t.TensorName)).Sum(t => t.Length);
            if (proof != null && historical)
            {
                string path = Path.Combine(proof.Directory, SourcePreservationResourceReceipt.FileName);
                if (File.Exists(path))
                {
                    var footprint = JsonSerializer.Deserialize<SourcePreservationResourceReceipt>(File.ReadAllBytes(path));
                    if (footprint?.Matches(proof.Result) == true && (footprint.PreservedComponentBytes != component ||
                        footprint.ExactComponentNames != null && !requested.SetEquals(footprint.ExactComponentNames)))
                        throw new InvalidDataException("Historical component and publication configuration differ.");
                }
            }
            if (row.Component != null && row.Component != component)
                throw new InvalidDataException("Stage component size conflicts with the source-bound recipe.");
            long next = entries.Where(t => mtp.Contains(t.TensorName)).Sum(t => t.Length);
            if (components.Count == 0 && native.ContainsKey("per_layer_token_embd.weight")) classification = null;
            var changed = entries.Where(t => cfg.Source.FreezeFormats.Contains(native[t.TensorName].Type) &&
                native[t.TensorName].Type != t.Type).ToDictionary(t => t.TensorName, t => new CompetitiveTensorLayout(
                    native[t.TensorName].Type, t.Type, t.Length));
            result.Add(row with
            {
                Map = id,
                Replay = changed.Count == 0 ? null :
                new CompetitiveSourceReplay(source, changed, row.Contributors is { Length: > 0 } ? row.Contributors : [row.Key]),
                Component = components.Count == 0 && native.ContainsKey("per_layer_token_embd.weight") ? null : component,
                Mtp = classification == null ? null : next,
                Trunk = classification == null ? null : entries.Sum(t => t.Length) - component - next,
                HeaderState = migrated || id != recipe.Sha256 ? "projected" : row.HeaderState,
                Originals = entries.Where(t => native[t.TensorName].PayloadSha256 == t.PayloadSha256).Select(t => t.TensorName).ToArray(),
                Header = migrated || id != recipe.Sha256 ? null : row.Header
            });
        }
        if (historical)
            donors = registered.Values.Where(d => result.Any(r => r.Donor == d ||
                r.Contributors?.Contains(d.Repo + "/" + d.File) == true)).ToArray();
        string? profile = native.Values.Where(t => !components.Contains(t.TensorName) && !mtpNames.Contains(t.TensorName))
            .GroupBy(t => t.Type).OrderByDescending(g => g.Sum(t => t.Length)).ThenBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.Key).FirstOrDefault();
        return new(campaign, source ?? model ?? campaign, matrix, revision, pplId, ppl, frozen, cfg.Source.FreezeFormats.ToArray(),
            donors, result.ToArray(), recipes, inventory, cfg.Paths.MagicQuantRoot, root, null, ModelId: model ?? campaign, ComponentNames: components.ToArray(), MtpNames: mtpNames.ToArray(), SourceProfile: profile, BaseModels: BaseModelIds(cfg.Readme.Frontmatter.GetValueOrDefault("base_model")),
            CardLicense: cfg.Readme.Frontmatter.GetValueOrDefault("license") as string,
            CardTags: BaseModelIds(cfg.Readme.Frontmatter.GetValueOrDefault("tags")),
            CardTitle: cfg.Readme.TitleModelNameOverride);
    }

    // Archived reviewed routes without a persisted mask. Never infer inactivity from names alone.
    internal static HashSet<string>? ComponentMask(string? source, string? evaluator, IEnumerable<string> names)
    {
        if (InactiveMtp.Local is {} live && live.Source == source && live.Evaluator == evaluator)
            return live.Native.Keys.ToHashSet();
        if (evaluator != null && (source == "6e5a3a7fe8900b49380ae36909ce78b926aa0a3b74d320f2504f591949b97d7e" &&
                evaluator == "52df391f36d90104097067bdbdb3a5531fc3059a254d1b6ff822fcd7697ee71b" ||
                MtpSourceMigration.For(source)?.Evaluator == evaluator))
            return names.Where(n => n.StartsWith("blk.40.", StringComparison.Ordinal)).ToHashSet();
        return null;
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
