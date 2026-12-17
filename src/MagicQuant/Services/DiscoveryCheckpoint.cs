using DuckDB.NET.Data;

namespace MagicQuant.Services;

// Receipts live in the same database as their derived rows. Publish last, after all writes.
// Even a matching input digest is insufficient if a different writer replaced the rows.
internal static class DiscoveryCheckpoint
{
    internal const string UniverseColumns = CombinationDuckDbSchema.SlotColumnList +
        ", IsProtectedAnchor, IsVirtualPredictionAnchor, AnchorBaselineRuntimeId, AnchorBaselineCanonicalKey, AnchorDisplayName, IsInsertedVirtualAnchor";
    internal const string PredictionColumns = UniverseColumns +
        ", BaseRankSafeKld, PredictedSizeBytes, PredictionConfidence, AdditiveKld, CrossTerm, RawInteractionKld, ProjectedKld";

    internal static async Task<string> SignatureAsync(DuckDBConnection c, string columns, CancellationToken ct)
    {
        using var cmd = c.CreateCommand();
        cmd.CommandText = $"""
            SELECT concat(count(*), ':', coalesce(sum(h),0), ':', coalesce(bit_xor(h),0))
            FROM (SELECT hash({columns}) h FROM tensor_configs);
            """;
        return (string)(await cmd.ExecuteScalarAsync(ct))!;
    }

    internal static async Task<bool> MatchesAsync(DuckDBConnection c, string stage, string key,
        string columns, CancellationToken ct, bool tableReady = true)
    {
        using var cmd = c.CreateCommand();
        cmd.CommandText = "CREATE TABLE IF NOT EXISTS mq_checkpoints(stage VARCHAR PRIMARY KEY, fingerprint VARCHAR, signature VARCHAR)";
        await cmd.ExecuteNonQueryAsync(ct);
        if (!tableReady) return false;
        cmd.CommandText = "SELECT signature FROM mq_checkpoints WHERE stage = ? AND fingerprint = ?";
        cmd.Parameters.Add(new DuckDBParameter { Value = stage });
        cmd.Parameters.Add(new DuckDBParameter { Value = key });
        return await cmd.ExecuteScalarAsync(ct) is string expected && expected == await SignatureAsync(c, columns, ct);
    }

    internal static async Task PublishAsync(DuckDBConnection c, string stage, string key, string columns, CancellationToken ct)
    {
        string signature = await SignatureAsync(c, columns, ct);
        using var cmd = c.CreateCommand();
        cmd.CommandText = "INSERT OR REPLACE INTO mq_checkpoints VALUES (?, ?, ?)";
        foreach (string value in new[] { stage, key, signature })
            cmd.Parameters.Add(new DuckDBParameter { Value = value });
        await cmd.ExecuteNonQueryAsync(ct);
    }
}
