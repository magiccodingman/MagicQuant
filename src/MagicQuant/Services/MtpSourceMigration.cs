using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text.Json;
using MQ.DB.Models;

namespace MagicQuant.Services;

// Explicit one-campaign CPU migration. Only a reviewed statement can opt in.
// The statement enumerates observations whose logs excluded the changed block.
// Never substitute an old digest for a new construction or a new measurement.
internal sealed record MtpSourceMigration(string Previous, string Current, string Evaluator,
    HashSet<string> Observations, string? PreviousStamp = null)
{
    private const string ApprovedDigest = "e9a065b4b35679a7a049d58e4fd04a50d5ab2845ae409a04c78dc42ee3a56eef";
    private static readonly ConcurrentDictionary<string, MtpSourceMigration> Loaded = new();

    internal static MtpSourceMigration? For(string? current)
    {
        if (current != "ab65e550e7364f891273ba032da1bd60298d2f87b744290434e79bb60cb8cd3a" ||
            Config.Current.Source.TensorInventoryDirectory is not string root) return null;
        string file = Path.Combine(root, "mtp-source-migration.json");
        if (Loaded.TryGetValue(file, out var cached)) return cached;
        if (!File.Exists(file)) return null;
        var bytes = File.ReadAllBytes(file);
        if (Convert.ToHexStringLower(SHA256.HashData(bytes)) != ApprovedDigest ||
            JsonSerializer.Deserialize<MtpSourceMigration>(bytes) is not { } result ||
            result.Current != current)
            throw new InvalidDataException("Unrecognized MTP source migration.");
        return Loaded.GetOrAdd(file, result);
    }

    internal bool Covers(BenchmarkEvidenceManifest? recorded, string evaluator) =>
        recorded != null && recorded.NativeSourceSha256 == Previous && recorded.EvaluatorHash == Evaluator &&
        evaluator == Evaluator && Observations.Contains(recorded.IdentityHash);

    internal bool SameEvaluatedPayloads(TensorRecipe prior, TensorRecipe revised) =>
        prior.PrimarySourceSha256 == Previous && revised.PrimarySourceSha256 == Current &&
        revised.DirectorySha256 == prior.DirectorySha256 && prior.Entries.Count == revised.Entries.Count &&
        prior.Entries.Zip(revised.Entries).All(pair =>
            pair.First.TensorName == pair.Second.TensorName && pair.First.Type == pair.Second.Type &&
            pair.First.Shape == pair.Second.Shape && pair.First.Length == pair.Second.Length &&
            (pair.First.PayloadSha256 == pair.Second.PayloadSha256 ||
             pair.First.TensorName.StartsWith("blk.40.", StringComparison.Ordinal)));
}
