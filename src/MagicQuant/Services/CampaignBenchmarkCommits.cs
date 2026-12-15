using MagicQuant.Runtime;
using Microsoft.EntityFrameworkCore;
using MQ.DB.Data;

namespace MagicQuant.Services;

/// <summary>Records campaign attribution atomically with successful benchmark evidence.</summary>
internal static class CampaignBenchmarkCommits
{
    internal sealed class Entry
    {
        public string Evidence { get; set; } = "";
        public string Request { get; set; } = "";
        public bool Fresh { get; set; }
    }

    internal static Task InitializeAsync(MagicQuantContext db, CancellationToken ct) =>
        db.Database.ExecuteSqlRawAsync("""
            CREATE TABLE IF NOT EXISTS mq_campaign_benchmark_commit (
                cohort TEXT NOT NULL,
                evidence TEXT NOT NULL,
                request TEXT NOT NULL,
                fresh INTEGER NOT NULL,
                PRIMARY KEY (cohort, evidence, request)
            )
            """, ct);

    internal static async Task RecordAsync(MagicQuantContext db, string evidence, bool fresh, CancellationToken ct)
    {
        if (PipelineTrace.CampaignIdentity is not { } cohort)
            return;

        string request = PipelineTrace.CandidateIdentity ?? string.Empty;
        await db.Database.ExecuteSqlInterpolatedAsync($"""
            INSERT INTO mq_campaign_benchmark_commit (cohort, evidence, request, fresh)
            VALUES ({cohort}, {evidence}, {request}, {fresh})
            ON CONFLICT(cohort, evidence, request) DO UPDATE SET fresh = MAX(fresh, excluded.fresh)
            """, ct);
    }

    internal static Task<List<Entry>> ReadAsync(MagicQuantContext db, string cohort, CancellationToken ct) =>
        db.Database.SqlQuery<Entry>($"""
            SELECT evidence AS Evidence, request AS Request, fresh AS Fresh
            FROM mq_campaign_benchmark_commit WHERE cohort = {cohort}
            """).ToListAsync(ct);

    internal static async Task RecoverAsync(CancellationToken ct)
    {
        if (PipelineTrace.CampaignIdentity is not { } cohort)
            return;
        await using var db = new MagicQuantContext();
        foreach (var entry in await ReadAsync(db, cohort, ct))
            PipelineTrace.RestoreBenchmarkCommit(entry.Evidence, entry.Request, entry.Fresh);
    }
}
