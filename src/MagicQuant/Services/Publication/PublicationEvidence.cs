using System.Text.Json;
using MQ.DB.Models;
using Microsoft.Data.Sqlite;

namespace MagicQuant.Services;

internal sealed record PublicationEvidence(BenchmarkResult Result, string Directory, JsonElement? Embedded)
{
    internal BenchmarkEvidenceManifest Evidence => Result.Evidence!;

    internal static bool Intact(BenchmarkEvidenceManifest e) =>
        e.SchemaVersion > 0 && e.Domains != null && BenchmarkEvidenceService.HasValidArtifactIdentity(e) &&
        e.RecipeHash.Length == 64 && e.ExecutionPolicyHash.Length == 64 &&
        e.IdentityHash.Length == 64 && e.IdentityHash == BenchmarkEvidenceService.ComputeIdentityHash(e) &&
        e.NativeSourceSha256.Length == 64 && e.EvaluatorHash.Length == 64 &&
        e.Domains.TryGetValue("general", out var d) && d.CorpusSha256.Length == 64 &&
        d.ReferenceDefinitionHash.Length == 64;

    internal static Choice Unresolved(Choice row, string reason) =>
        row with { Kld = null, Ppl = null, Reference = null, ScoreIssue = reason };

    internal Choice Bind(Choice row, string? source, bool projected, string? expectedEvaluator)
    {
        var e = Evidence;
        var d = e.Domains?.GetValueOrDefault("general");
        if (!Intact(e) || !BenchmarkEvidenceService.HasValidMetrics(Result, ["general"], true) ||
            !BenchmarkEvidenceService.HasConsistentRetainedKld(Result, Directory, ["general"]) || e.SaveLogits || !e.CompareLogits || d?.ReferenceLogitsSha256?.Length != 64 ||
            (source != e.NativeSourceSha256 && MtpSourceMigration.For(source)?.Covers(e, e.EvaluatorHash) != true) ||
            expectedEvaluator != null && e.EvaluatorHash != expectedEvaluator ||
            e.IdentityHash != row.Observation || !Result.Perplexity.TryGetValue("general", out var m) ||
            m.Kld is not double kld || !double.IsFinite(kld) || kld < 0 || !double.IsFinite(m.Ppl) || m.Ppl <= 0 ||
            row.Kld != null && row.Kld != kld || row.Ppl != null && row.Ppl != m.Ppl ||
            !projected && (Result.ModelSizeBytes ?? (ulong?)e.SelectedGraph?.ProjectedSerializedBytes) is ulong size &&
            row.Bytes != (long)size)
            return Unresolved(row, "conflicting or incomplete General observation");
        return row with { Kld = kld, Ppl = m.Ppl, Reference = d.ReferenceLogitsSha256,
            Corpus = d.CorpusSha256, Evaluator = e.EvaluatorHash, Threads = e.QuantizerThreadCount,
            EvaluationContract = SelectionArchive.Hash($"{e.ExecutionPolicyHash}|{e.TokenTarget}|{d.ReferenceDefinitionHash}") };
    }

    internal Choice Header(Choice row)
    {
        var e = Evidence;
        if (e.SelectedGraph == null) return row;
        string path = Path.Combine(Directory, GraphBenchmarkReceipt.FileName);
        try
        {
            var r = Embedded?.Deserialize<GraphBenchmarkReceipt>() ??
                (File.Exists(path) ? JsonSerializer.Deserialize<GraphBenchmarkReceipt>(File.ReadAllBytes(path)) : null);
            if (r == null) return row with { MetadataIssue = "unknown historical graph header" };
            if (r.Bind(e, "general") != e.SelectedGraph)
                return row with { MetadataIssue = "graph receipt identity mismatch" };
            // Local graph construction passes no native metadata override to ExportWithMetadataAsync.
            if (Embedded != null && e.SelectedGraph.ConstructionSha256 == null)
                return row with { HeaderState = "none" };
            var header = r.Production?.NativeMetadataSha256 ?? r.Composition?.NativeMetadataSha256 ??
                r.Construction?.CarrierMetadataSha256;
            return row with { Header = header, Encoder = r.Production?.Invocation.Toolchain,
                HeaderState = header != null ? "bound" : r.Layout.ProjectedMetadataSha256 == null ? "none" : "unknown",
                MetadataIssue = header == null && r.Layout.ProjectedMetadataSha256 != null ? "unbound projected header" : null };
        }
        catch (Exception ex) when (ex is JsonException or InvalidDataException or ArgumentException or NullReferenceException)
        { return row with { MetadataIssue = "incompatible graph receipt" }; }
    }

    // Historical directory receipts contain immutable upstream names, unlike today's provider list.
    internal static Donor? Acquisition(JsonElement report)
    {
        if (!report.TryGetProperty("Provenance", out var kind) || kind.GetString() != "pinned-provider-type-map") return null;
        string? repo = null, revision = null;
        var files = new List<string>();
        foreach (var shard in report.GetProperty("Shards").EnumerateArray())
        {
            var pin = shard.GetProperty("Source").Deserialize<HuggingFacePinnedObject>();
            if (pin?.Uri is not { IsAbsoluteUri: true, Host: "huggingface.co", Scheme: "https" } uri ||
                pin.ObjectSha256 is not { Length: 64 } || !pin.ObjectSha256.All(Uri.IsHexDigit) || pin.Length <= 0) return null;
            var parts = uri.AbsolutePath.TrimStart('/').Split('/');
            if (parts.Length < 5 || parts[2] != "resolve" || parts[3] != pin.Revision) return null;
            var project = Uri.UnescapeDataString(parts[0] + "/" + parts[1]);
            repo ??= project;
            revision ??= pin.Revision;
            if (repo != project || revision != pin.Revision) return null;
            files.Add(Uri.UnescapeDataString(string.Join("/", parts.Skip(4))));
        }
        if (files.Count == 0) return null;
        var donor = new Donor(files[0], repo!, revision, files[0], files.Count == 1 ? [] : files.ToArray());
        return donor.Links.Length == files.Count ? donor : null;
    }

    internal static IEnumerable<Donor> Acquisitions(string root)
    {
        var logs = Path.Combine(root,"Logs","Quantization");
        if (!System.IO.Directory.Exists(logs)) yield break;
        foreach (string file in System.IO.Directory.EnumerateFiles(logs, "*.donor-directory.json"))
        {
            Donor? donor;
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllBytes(file));
                donor = Acquisition(doc.RootElement);
            }
            catch (Exception e) when (e is JsonException or InvalidOperationException or KeyNotFoundException) { continue; }
            if (donor != null) yield return donor;
        }
    }

    // Detached read, no EF migrations and no campaign startup.
    internal static Dictionary<string, HashSet<string>> Coordinates(string? root, string model, string? matrix)
    {
        var result = new Dictionary<string, HashSet<string>>();
        if (root == null) return result;
        var path = Path.Combine(root,"MagicQuant_SQLite.db");
        if (!File.Exists(path)) return result;
        using var db = new SqliteConnection(new SqliteConnectionStringBuilder
            { DataSource = path, Mode = SqliteOpenMode.ReadOnly, Pooling = false }.ToString());
        db.Open();
        using var cmd = db.CreateCommand();
        cmd.CommandText = "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='AiBenchmarks'";
        if (Convert.ToInt64(cmd.ExecuteScalar()) == 0) return result;
        cmd.CommandText = """
            SELECT b.EvidenceIdentityHash,m.UniqueHash,i.IdentityHash,t.BaseQuant,t.Embeddings,t.LmHead,
                   t.AttnQ,t.AttnKV,t.AttnOutput,t.FfnUpGate,t.FfnDown,t.MoeExperts,t.MoeRouter
              FROM AiBenchmarks b JOIN AiModelHashes m ON m.Id=b.AiModelHashId
              JOIN TensorCombos t ON t.Id=b.TensorComboId
              LEFT JOIN ImatrixDefinitions i ON i.Id=b.ImatrixDefinitionId
             WHERE b.EvidenceIdentityHash IS NOT NULL
            """;
        using var reader = cmd.ExecuteReader();
        while (reader.Read())
        {
            string id = reader.GetString(0);
            if (!result.TryGetValue(id, out var keys)) result[id] = keys = [];
            if (reader.GetString(1) == model && (reader.IsDBNull(2) ? null : reader.GetString(2)) == matrix)
                keys.Add(string.Join(":", Enumerable.Range(3,10).Select(reader.GetInt32)));
        }
        return result;
    }
}
