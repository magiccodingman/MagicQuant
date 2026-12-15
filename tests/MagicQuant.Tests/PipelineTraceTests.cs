using System.Text.Json;
using MagicQuant.Runtime;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PipelineTraceTests
{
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
