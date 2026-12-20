using Microsoft.EntityFrameworkCore;
using System.Text.Json;
using MagicQuant.Runtime;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PipelineTraceTests
{
    [Fact]
    public async Task Benchmark_commit_attribution_recovers_only_committed_evidence_for_the_same_campaign()
    {
        string root = Path.Combine(Path.GetTempPath(), $"mq-commit-{Guid.NewGuid():N}");
        try
        {
            using var trace = PipelineTrace.OpenProduction(root, null, "fixture");
            using var span = trace.BeginRoot();
            PipelineTrace.Event("brrr.discovery-ready", new { sourceIdentity = "source" });
            string cohort = Assert.IsType<string>(PipelineTrace.CampaignIdentity);

            await using var connection = new Microsoft.Data.Sqlite.SqliteConnection("Data Source=:memory:");
            await connection.OpenAsync();
            var options = new Microsoft.EntityFrameworkCore.DbContextOptionsBuilder<MQ.DB.Data.MagicQuantContext>()
                .UseSqlite(connection).Options;
            await using var db = new MQ.DB.Data.MagicQuantContext(options);
            await CampaignBenchmarkCommits.InitializeAsync(db, default);
            using (PipelineTrace.Begin("candidate.evaluate", "case"))
            {
                await using (var incomplete = await db.Database.BeginTransactionAsync())
                    await CampaignBenchmarkCommits.RecordAsync(db, "interrupted", true, default);
                await using var complete = await db.Database.BeginTransactionAsync();
                await CampaignBenchmarkCommits.RecordAsync(db, "saved", true, default);
                await CampaignBenchmarkCommits.RecordAsync(db, "saved", false, default);
                await complete.CommitAsync();
            }

            var entry = Assert.Single(await CampaignBenchmarkCommits.ReadAsync(db, cohort, default));
            Assert.Equal("saved", entry.Evidence);
            Assert.Equal("case", entry.Request);
            Assert.True(entry.Fresh);
            Assert.Empty(await CampaignBenchmarkCommits.ReadAsync(db, "different", default));
            PipelineTrace.RestoreBenchmarkCommit(entry.Evidence, entry.Request, entry.Fresh);
            trace.Complete("suspended");

            string report = Assert.Single(Directory.GetFiles(root, "*.metrics.json", SearchOption.AllDirectories));
            using var json = JsonDocument.Parse(File.ReadAllText(report));
            Assert.Equal(1, json.RootElement.GetProperty("campaignRequestJournal")
                .GetProperty("distinctFreshEvidence").GetInt32());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Preparation_forecasts_are_paired_with_ready_events_before_the_admission_wait()
    {
        string root = Path.Combine(Path.GetTempPath(), $"mq-preparation-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        long clock = System.Diagnostics.Stopwatch.Frequency;
        try
        {
            var report = new ProductionPerformanceReport(Path.Combine(root, "segment.jsonl"), root, "case", "run", DateTimeOffset.UtcNow);
            for (int attempt = 1; attempt <= 4; attempt++)
            {
                int start = attempt * 5;
                string candidate = $"case-{attempt}";
                report.Observe(JsonSerializer.SerializeToElement(new
                {
                    name = "brrr.batch-actionable", tick = start * clock, batch = attempt,
                    outcome = new { stage = "isolation", candidates = new[] { candidate } },
                }));
                report.Observe(JsonSerializer.SerializeToElement(new
                {
                    name = "queue.gpu", start = (start + 2) * clock, end = (start + 3) * clock,
                    batch = attempt, correlation = candidate, outcome = new { UsesGpu = true },
                }));
            }

            report.Publish("complete", 26 * clock);
            using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "segment.metrics.json")));
            var demand = json.RootElement.GetProperty("preparationDemand");
            Assert.Equal(8, demand.GetProperty("actionableToEvaluatorReadySeconds").GetProperty("sum").GetDouble());
            Assert.Equal(4, demand.GetProperty("readyToAdmissionSeconds").GetProperty("sum").GetDouble());
            Assert.Equal(1, demand.GetProperty("forecastsIssued").GetInt32());
            Assert.Equal(0, demand.GetProperty("forecastAbsoluteErrorSeconds").GetProperty("sum").GetDouble());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Runtime_report_separates_sustained_readiness_and_prospective_single_slot_release()
    {
        string root = Path.Combine(Path.GetTempPath(), $"mq-release-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        long clock = System.Diagnostics.Stopwatch.Frequency;
        try
        {
            var report = new ProductionPerformanceReport(Path.Combine(root, "segment.jsonl"), root, "case", "run", DateTimeOffset.UtcNow);
            void Observe(string name, int second, object outcome) =>
                report.Observe(JsonSerializer.SerializeToElement(new { name, tick = second * clock, outcome }));

            Observe("brrr.discovery-ready", 1, new { sourceIdentity = "source" });
            foreach (int seconds in new[] { 2, 22, 42 })
                Observe("brrr.calibrated-readiness", seconds, new { requiredLogicalBytes = 100, unresolvedEncodingBytes = 0 });

            for (int attempt = 0; attempt < 4; attempt++)
            {
                var cohort = new { devices = new[] { 1 }, usesGpu = true, profile = "shared", requestedVramBytes = 100, leaseId = $"lease-{attempt}" };
                int start = 3 + attempt * 5;
                Observe("gpu.scheduler", start, new
                {
                    cohort.devices, cohort.usesGpu, cohort.profile, cohort.requestedVramBytes, cohort.leaseId,
                    action = "dispatch", activeGpuLeases = 1,
                });
                Observe("gpu.scheduler", start + 3, new
                {
                    cohort.devices, cohort.usesGpu, cohort.profile, cohort.requestedVramBytes, cohort.leaseId,
                    action = "finish", activeGpuLeases = 0,
                });
            }

            report.Publish("complete", 61 * clock);
            using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "segment.metrics.json")));
            var runway = json.RootElement.GetProperty("runwayForecast");
            Assert.Equal(1, runway.GetProperty("issued").GetInt32());
            var errors = runway.GetProperty("validatedAbsoluteErrorSeconds");
            Assert.Equal(1, errors.GetProperty("count").GetInt32());
            Assert.Equal(0, errors.GetProperty("sum").GetDouble());
            Assert.Equal(1, json.RootElement.GetProperty("matureReadiness").GetProperty("sustainedHighReadinessWindows").GetInt32());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Production_readiness_uses_the_issuance_inventory_instead_of_the_warmer_lookup()
    {
        string root = Path.Combine(Path.GetTempPath(), $"mq-readiness-{Guid.NewGuid():N}");
        try
        {
            using (var trace = PipelineTrace.OpenProduction(root, null, "fixture"))
            using (trace.BeginRoot())
            {
                using (PipelineTrace.Begin("candidate.batch"))
                {
                    PipelineTrace.Event("brrr.batch-requests-issued", new
                    {
                        candidates = new[] { "candidate-a" },
                        sourceSha256 = "source",
                        verifiedEncodings = new[] { "ready" },
                    });
                    using (PipelineTrace.Begin("candidate.evaluate", "candidate-a"))
                    {
                        PipelineTrace.Event("brrr.calibrated-readiness", new
                        {
                            sourceSha256 = "source",
                            requiredLogicalBytes = 100,
                            unchangedSourceBytes = 40,
                            unresolvedEncodingBytes = 0,
                            encodingDemands = new[] { new { contract = "ready", bytes = 30 }, new { contract = "late", bytes = 30 } },
                        });
                    }
                }
                trace.Complete("suspended");
            }

            string report = Assert.Single(Directory.GetFiles(root, "*.metrics.json", SearchOption.AllDirectories));
            using var json = JsonDocument.Parse(File.ReadAllText(report));
            var issuance = json.RootElement.GetProperty("requestIssuanceReadiness");
            Assert.Equal(70, issuance.GetProperty("verifiedReadyBytesLowerBound").GetInt64());
            Assert.Equal(100, issuance.GetProperty("requiredBytes").GetInt64());
            var lookup = json.RootElement.GetProperty("firstLookupReadiness");
            Assert.Equal(100, lookup.GetProperty("readyBytes").GetInt64());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Request_journal_recovers_without_a_terminal_report_and_preserves_committed_evidence()
    {
        string root = Path.Combine(Path.GetTempPath(), $"mq-journal-{Guid.NewGuid():N}");
        try
        {
            using (var prior = PipelineTrace.OpenProduction(root, null, "fixture"))
            using (prior.BeginRoot())
            {
                MarkDiscovery();
                PipelineTrace.Event("brrr.batch-request-start", new { candidates = new[] { "a", "b", "c" } });
                PipelineTrace.Event("candidate.terminal", new { key = "a", state = "Completed" });
                PipelineTrace.Event("candidate.terminal", new { key = "b", state = "Failed" });
                PipelineTrace.Event("benchmark.committed", new { candidate = true, identity = "same", fresh = true });
            }

            using (var next = PipelineTrace.OpenProduction(root, null, "fixture"))
            using (next.BeginRoot())
            {
                MarkDiscovery();
                PipelineTrace.Event("brrr.batch-request-start", new { candidates = new[] { "a", "b" } });
                PipelineTrace.Event("benchmark.committed", new { candidate = true, identity = "same", fresh = false });
                next.Complete("suspended");
            }

            string report = Assert.Single(Directory.GetFiles(root, "*.metrics.json", SearchOption.AllDirectories));
            using var json = JsonDocument.Parse(File.ReadAllText(report));
            var journal = json.RootElement.GetProperty("campaignRequestJournal");
            Assert.Equal(3, journal.GetProperty("distinctRequests").GetInt32());
            Assert.Equal(new[] { "b", "c" }, journal.GetProperty("pendingRequests")
                .EnumerateArray().Select(item => item.GetString()).ToArray());
            Assert.Equal(1, journal.GetProperty("distinctCommittedEvidence").GetInt32());
            Assert.Equal(1, journal.GetProperty("distinctFreshEvidence").GetInt32());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }

        static void MarkDiscovery() => PipelineTrace.Event("brrr.discovery-ready", new
        {
            sourceIdentity = "source", calibrationIdentity = "matrix", profileIdentity = "profile",
            evaluationIdentity = "runtime",
        });
    }

    [Fact]
    public async Task Parallel_workers_share_a_parent_without_inheriting_each_others_correlation()
    {
        var directory = Directory.CreateTempSubdirectory();
        string path = Path.Combine(directory.FullName, "trace.jsonl");
        try
        {
            using (var trace = PipelineTrace.Open(path)!)
            {
                using (trace.BeginRoot())
                    await Task.WhenAll(Measure("a"), Measure("b"));
                trace.Complete("completed");
            }

            var records = File.ReadLines(path)
                .Select(line => JsonSerializer.Deserialize<JsonElement>(line).GetProperty("value"))
                .Where(row => row.GetProperty("eventType").GetString() == "span").ToArray();
            var root = Assert.Single(records, row => row.GetProperty("name").GetString() == "pipeline");
            var candidates = records.Where(row => row.GetProperty("name").GetString() == "candidate").ToArray();
            Assert.Equal(2, candidates.Length);
            foreach (var candidate in candidates)
            {
                Assert.Equal(root.GetProperty("id").GetInt64(), candidate.GetProperty("parent").GetInt64());
                var worker = Assert.Single(records, row => row.GetProperty("name").GetString() == "worker"
                    && row.GetProperty("correlation").GetString() == candidate.GetProperty("correlation").GetString());
                Assert.Equal(candidate.GetProperty("id").GetInt64(), worker.GetProperty("parent").GetInt64());
                Assert.InRange(worker.GetProperty("start").GetInt64(), candidate.GetProperty("start").GetInt64(),
                    candidate.GetProperty("end").GetInt64());
            }
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task Scheduler_trace_distinguishes_multi_device_leases_from_device_reservations()
    {
        var directory = Directory.CreateTempSubdirectory();
        string path = Path.Combine(directory.FullName, "trace.jsonl");
        try
        {
            using (var trace = PipelineTrace.Open(path)!)
            using (trace.BeginRoot())
            {
                var scheduler = new GpuResourceScheduler();
                await using var gpu = await scheduler.AcquireAsync([new BenchmarkSlot(0, "shared", [0, 1], 1, [])]);
                await using var cpu = await scheduler.AcquireAsync([new BenchmarkSlot(1, "cpu", [], 0, [])]);
            }

            var observations = File.ReadLines(path)
                .Select(line => JsonSerializer.Deserialize<JsonElement>(line).GetProperty("value"))
                .Where(row => row.GetProperty("eventType").GetString() == "point"
                    && row.GetProperty("name").GetString() == "gpu.scheduler")
                .Select(row => row.GetProperty("outcome"))
                .Select(row => (row.GetProperty("activeGpuLeases").GetInt32(),
                    row.GetProperty("activeCpuLeases").GetInt32(),
                    row.GetProperty("activeReservations").GetInt32()));
            Assert.Equal([(1, 0, 2), (1, 1, 3), (1, 0, 2), (0, 0, 0)], observations);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    private static async Task Measure(string id)
    {
        using var candidate = PipelineTrace.Begin("candidate", id);
        await Task.Yield();
        using var worker = PipelineTrace.Begin("worker");
        await Task.Yield();
    }
}
