using System.Security.Cryptography;
using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB;

namespace MagicQuant.Services;

internal static class MeasuredSelectionCheckpoint
{
    internal const string FileName = "magicquant.measured-frontier.json";

    internal static async Task<PredictionGuidedSelectionResult> ReadAsync(string digest,
        HybridBenchmarkRepository repository, CancellationToken ct)
    {
        string path = Path.Combine(Cache.OutputDirectory!, "magicquant-manifest", FileName);
        byte[] bytes = await File.ReadAllBytesAsync(path, ct);
        if (!string.Equals(Convert.ToHexStringLower(SHA256.HashData(bytes)), digest, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Measured frontier changed at {path}.");
        using var document = JsonDocument.Parse(bytes);
        var rows = await repository.LoadAllBenchmarkSnapshotsForCurrentContextAsync(ct: ct);
        return Restore(document.RootElement, Cache.CurrentModelId!,
            Cache.IsImatrixAvailable ? Cache.ActiveImatrixIdentityHash : null, rows);
    }

    internal static PredictionGuidedSelectionResult Restore(JsonElement root, string model, string? matrix,
        IEnumerable<BenchmarkSnapshotRecord> current)
    {
        if (root.GetProperty("schemaVersion").GetInt32() != 1 ||
            root.GetProperty("modelId").GetString() != model || root.GetProperty("imatrixIdentity").GetString() != matrix)
            throw new InvalidDataException("Frontier schema, model or calibration identity changed.");

        var index = current.ToDictionary(x => TensorConfigIdentity.ToKey(x.Config), StringComparer.Ordinal);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var measurements = new List<BenchmarkSnapshotRecord>();
        var preSpacing = new List<BenchmarkSnapshotRecord>();
        var curated = new List<BenchmarkSnapshotRecord>();
        var frontier = new List<BenchmarkSnapshotRecord>();
        var eliminations = new List<BaselineEliminationRecord>();
        var issues = new List<string>();
        foreach (var item in root.GetProperty("measurements").EnumerateArray())
        {
            var record = item.GetProperty("observation");
            string key = record.GetProperty("key").GetString()!;
            if (!seen.Add(key)) throw new InvalidDataException($"Ambiguous archived coordinate {key}.");
            if (!index.TryGetValue(key, out var row))
            {
                issues.Add($"{key} missing compatible General evidence for {record.GetProperty("evidenceIdentityHash")}");
                continue;
            }
            if (row.EvidenceIdentityHash is not { Length: 64 } ||
                row.EvidenceIdentityHash != record.GetProperty("evidenceIdentityHash").GetString())
                issues.Add($"{key} measurement identity changed");
            if (!MeasuredFrontierArchive.HasValidMetrics(row) || row.SizeBytes != record.GetProperty("sizeBytes").GetUInt64() ||
                row.Kld != record.GetProperty("kld").GetDouble() || row.Ppl != record.GetProperty("ppl").GetDouble())
                issues.Add($"{key} size, KLD or perplexity changed");
            measurements.Add(row);
            if (item.TryGetProperty("inPreSpacingSelection", out var before) && before.GetBoolean())
                preSpacing.Add(row);
            if (item.GetProperty("inCuratedSelection").GetBoolean()) curated.Add(row);
            if (item.GetProperty("onUnspacedFrontier").GetBoolean()) frontier.Add(row);
            foreach (var removal in item.GetProperty("recordedEliminations").EnumerateArray())
            {
                string winner = removal.GetProperty("winnerKey").GetString()!;
                if (!index.TryGetValue(winner, out var leader) || leader.SizeBytes != removal.GetProperty("winnerBytes").GetUInt64()
                    || leader.Kld != removal.GetProperty("winnerKld").GetDouble())
                    issues.Add($"{key} elimination witness {winner} missing or changed");
                else eliminations.Add(new() { Eliminated = row, Eliminator = leader, Reason = removal.GetProperty("reason").GetString()! });
            }
        }
        foreach (string extra in index.Keys.Except(seen)) issues.Add($"{extra} new measurement absent from archive");
        if (issues.Count != 0) throw new InvalidDataException(string.Join(Environment.NewLine, issues));
        if (measurements.Count == 0 || (curated.Count == 0 &&
            (preSpacing.Count == 0 || preSpacing.Any(x => !x.IsNativeReference))) ||
            curated.Count != root.GetProperty("curatedCount").GetInt32() ||
            measurements.Count != root.GetProperty("measuredCount").GetInt32() ||
            frontier.Count != root.GetProperty("unspacedFrontierCount").GetInt32())
            throw new InvalidDataException("Incomplete measured frontier.");
        // Validate historical counts first. A legacy reference could have displaced
        // another row or widened the spacing gap even if it later lost a tie.
        static bool Spacing(BaselineEliminationRecord row) =>
            row.Reason.StartsWith("meaningful spacing collapse", StringComparison.Ordinal);
        if (curated.Any(x => x.IsNativeReference) || eliminations.Any(x =>
            Spacing(x) && (x.Eliminated.IsNativeReference || x.Eliminator.IsNativeReference)))
        {
            if (preSpacing.Count == 0)
                preSpacing.AddRange(curated.Concat(eliminations.Where(Spacing).Select(x => x.Eliminated)).Distinct());
            eliminations.RemoveAll(Spacing);
            var engine = new FinalRealBenchmarkEliminationService();
            var spaced = MeasuredSurvivorSpacing.Apply(preSpacing, eliminations, engine,
                Config.SelectionMinimumNeighborGapFractionOfGlobalSpan);
            curated = engine.Eliminate(spaced).Survivors.ToList();
        }
        return new() { MeasuredSnapshots = measurements, Survivors = curated, UnspacedFrontier = frontier, Eliminations = eliminations };
    }
}
