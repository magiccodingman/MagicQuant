using System.Diagnostics;
using System.Text.Json;

namespace MagicQuant.Runtime;

/// <summary>Summarizes durable process telemetry without assuming that evaluator leases are useful GPU work.</summary>
internal sealed class ProductionPerformanceReport(string tracePath, string campaignDirectory, string campaign, string run, DateTimeOffset started)
{
    private readonly CampaignRequestJournal _requestJournal = new(campaignDirectory, run, started);
    private long _nextReport = 60 * Stopwatch.Frequency;
    private long _discoveryReady = -1;
    private long _finalization = -1;
    private long _review = -1;
    private long _schedulerTick;
    private long _gpuLeaseTicks;
    private long _readyQueueTicks;
    private long _startupPayloadBytes;
    private int _startupPayloadTensors;
    private int _gpuLeases;
    private int _readyDepth;
    private readonly Dictionary<string, int> _routes = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _fallbacks = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _terminalStatuses = new(StringComparer.Ordinal);
    private readonly List<double> _encodingSeconds = [];
    private readonly List<double> _preparationSeconds = [];
    private long _newEncodedBytes;
    private long _duplicateBytesAvoided;
    private long _durableGrowth;
    private readonly Dictionary<long, BatchInventory> _batchInventories = new();
    private int _issuanceReadinessObservations;
    private long _issuanceReadyBytes;
    private long _issuanceRequiredBytes;
    private long _readyBytes;
    private long _requiredBytes;
    private long _readyContracts;
    private long _requiredContracts;
    private int _readinessObservations;
    private int _uncoveredReadiness;
    private int _issuedRequests;
    private int _physicalBuilds;
    private int _scorerInvocations;
    private double _scorerSeconds;
    private long _stagingReclaimed;
    private string? _inputIdentity;
    private readonly HashSet<string> _committed = new(StringComparer.Ordinal);
    private readonly HashSet<string> _freshMeasurements = new(StringComparer.Ordinal);

    internal void Observe(JsonElement evt)
    {
        string? name = ReadString(evt, "name");
        if (name == null)
            return;
        long tick = ReadLong(evt, "tick");
        if (tick == 0)
            tick = ReadLong(evt, "end");
        evt.TryGetProperty("outcome", out JsonElement outcome);
        double duration = Seconds(Math.Max(0, ReadLong(evt, "end") - ReadLong(evt, "start")));
        switch (name)
        {
            case "brrr.discovery-ready":
                _discoveryReady = tick;
                _inputIdentity = MagicQuant.Services.BenchmarkEvidenceService.HashJson(new
                {
                    source = ReadString(outcome, "sourceIdentity"),
                    matrix = ReadString(outcome, "calibrationIdentity"),
                    profile = ReadString(outcome, "profileIdentity"),
                    evaluation = ReadString(outcome, "evaluationIdentity"),
                });
                _requestJournal.Bind(_inputIdentity);
                break;
            case "brrr.finalization-start": _finalization = tick; break;
            case "brrr.owner-review-ready": _review = tick; break;
            case "brrr.startup-inventory":
                _startupPayloadBytes = ReadLong(outcome, "encodedBytes");
                _startupPayloadTensors = (int)ReadLong(outcome, "encodedTensors");
                break;
            case "gpu.scheduler":
                IntegrateScheduler(tick);
                _gpuLeases = (int)ReadLong(outcome, "activeGpuLeases");
                _readyDepth = (int)ReadLong(outcome, "readyDepth");
                break;
            case "brrr.batch-request-start":
                if (outcome.ValueKind == JsonValueKind.Object && outcome.TryGetProperty("candidates", out var issued) &&
                    issued.ValueKind == JsonValueKind.Array)
                    _requestJournal.Issue(issued.EnumerateArray().Select(item => item.GetString()!).ToArray());
                break;
            case "brrr.batch-requests-issued":
                if (outcome.ValueKind == JsonValueKind.Object && outcome.TryGetProperty("candidates", out var candidates) &&
                    candidates.ValueKind == JsonValueKind.Array)
                {
                    _issuedRequests += candidates.GetArrayLength();
                    if (ReadLong(evt, "batch") is > 0 and var batch &&
                        ReadString(outcome, "sourceSha256") is { } source &&
                        outcome.TryGetProperty("verifiedEncodings", out var encodings) && encodings.ValueKind == JsonValueKind.Array)
                    {
                        var unambiguous = candidates.EnumerateArray().Select(item => item.GetString()!)
                            .GroupBy(key => key, StringComparer.Ordinal).Where(group => group.Count() == 1)
                            .Select(group => group.Key).ToHashSet(StringComparer.Ordinal);
                        _batchInventories[batch] = new BatchInventory(source, unambiguous,
                            encodings.EnumerateArray().Select(item => item.GetString()!).ToHashSet(StringComparer.Ordinal));
                    }
                }
                break;
            case "candidate.batch":
                _batchInventories.Remove(ReadLong(evt, "batch"));
                break;
            case "candidate.evaluate":
                Increment(_routes, ReadString(outcome, "route") ?? "interrupted-or-unrecorded");
                break;
            case "candidate.terminal":
                string state = ReadString(outcome, "state") ?? "unrecorded";
                Increment(_terminalStatuses, state);
                if (ReadString(outcome, "key") is string request)
                    _requestJournal.Finish(request, state);
                break;
            case "benchmark.committed":
                if (ReadBool(outcome, "candidate") && ReadString(outcome, "identity") is string identity)
                {
                    _committed.Add(identity);
                    bool fresh = ReadBool(outcome, "fresh");
                    if (fresh)
                        _freshMeasurements.Add(identity);
                    _requestJournal.Commit(identity, fresh);
                }
                break;
            case "graph.calibrated-fallback":
                Increment(_fallbacks, ReadString(outcome, "reason") ?? "unrecorded");
                _uncoveredReadiness++;
                break;
            case "inventory.retain-unique-payloads":
                _newEncodedBytes += ReadLong(outcome, "uniqueEncodedBytes");
                _duplicateBytesAvoided += ReadLong(outcome, "duplicateBytesAvoided");
                _durableGrowth += ReadLong(outcome, "retainedBytes");
                break;
            case "brrr.calibrated-readiness":
                _readinessObservations++;
                long bytes = ReadLong(outcome, "requiredLogicalBytes");
                _requiredBytes += bytes;
                _readyBytes += bytes - ReadLong(outcome, "unresolvedEncodingBytes");
                _requiredContracts += ReadLong(outcome, "requiredEncodingContracts");
                _readyContracts += ReadLong(outcome, "readyEncodingContracts");
                ObserveIssuanceReadiness(evt, outcome, bytes);
                break;
            case "encoding.calibrated-batch": _encodingSeconds.Add(duration); break;
            case "graph.compose-calibrated": _preparationSeconds.Add(duration); break;
            case "native.quantization-build": _physicalBuilds++; break;
            case "scratch.reclaimed": _stagingReclaimed += ReadLong(outcome, "allocatedBytes"); break;
            case "native.process" when ReadString(outcome, "executable") == "llama-perplexity":
                _scorerInvocations++;
                _scorerSeconds += duration;
                break;
        }

        if (tick >= _nextReport)
        {
            _nextReport = tick + 60 * Stopwatch.Frequency;
            Publish("running", tick);
        }
    }

    internal void Publish(string status, long tick)
    {
        IntegrateScheduler(tick);
        var ended = DateTimeOffset.UtcNow;
        long discoveryEnd = _finalization >= 0 ? _finalization : tick;
        var totals = ReadSegments(ended, tick);
        var report = new
        {
            standardVersion = "1.2",
            campaign,
            inputIdentity = _inputIdentity,
            run,
            status,
            trace = Path.GetFileName(tracePath),
            startedUtc = started,
            updatedUtc = ended,
            activeElapsedSeconds = Seconds(tick),
            startupSeconds = Seconds(_discoveryReady >= 0 ? _discoveryReady : tick),
            discoverySeconds = _discoveryReady >= 0 ? Seconds(Math.Max(0, discoveryEnd - _discoveryReady)) : (double?)null,
            finalizationSeconds = _finalization >= 0 ? Seconds(Math.Max(0, (_review >= 0 ? _review : tick) - _finalization)) : (double?)null,
            ownerReviewWaitSeconds = _review >= 0 ? Seconds(tick - _review) : (double?)null,
            campaignTotals = totals,
            campaignRequestJournal = _requestJournal.Snapshot(),
            committed = _committed.Order(StringComparer.Ordinal).ToArray(),
            freshMeasurements = _freshMeasurements.Order(StringComparer.Ordinal).ToArray(),
            issuedRequests = _issuedRequests,
            observedRoutes = _routes,
            terminalRequests = _terminalStatuses,
            physicalNativeBuilds = _physicalBuilds,
            graphFallbackReasons = _fallbacks,
            startupInventory = new { encodedBytes = _startupPayloadBytes, encodedTensors = _startupPayloadTensors },
            newUniqueEncodedBytes = _newEncodedBytes,
            duplicateBytesAvoided = _duplicateBytesAvoided,
            durableGrowthBytes = _durableGrowth,
            scratchReclaimedBytes = _stagingReclaimed,
            encodingSeconds = Samples(_encodingSeconds),
            preparationSeconds = Samples(_preparationSeconds),
            firstLookupReadiness = new
            {
                observations = _readinessObservations, routesWithoutCompleteCoverage = _uncoveredReadiness,
                readyBytes = _readyBytes, requiredBytes = _requiredBytes,
                readyContracts = _readyContracts, requiredContracts = _requiredContracts,
            },
            requestIssuanceReadiness = new
            {
                observations = _issuanceReadinessObservations,
                verifiedReadyBytesLowerBound = _issuanceReadyBytes,
                requiredBytes = _issuanceRequiredBytes,
                percentLowerBound = _issuanceRequiredBytes > 0 ? 100d * _issuanceReadyBytes / _issuanceRequiredBytes : (double?)null,
            },
            scheduler = new { gpuLeaseSeconds = Seconds(_gpuLeaseTicks), readyQueueWallSeconds = Seconds(_readyQueueTicks),
                observedScorerInvocations = _scorerInvocations, scorerProcessSeconds = _scorerSeconds },
            unavailable = new Dictionary<string, string>
            {
                ["usefulGpuDutyCycle"] = "Native evaluator process time includes load, CPU work and teardown.",
                ["matureRunwayAndEfficiency"] = "No compatible feasible-capacity, prospective demand and useful-work denominators were measured.",
                ["exactRequestIssuanceReadiness"] = "Inventory snapshots and resolved native plans occur at separate request boundaries.",
            },
        };

        string path = Path.ChangeExtension(tracePath, ".metrics.json");
        string stage = path + ".tmp";
        using (var output = new FileStream(stage, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            JsonSerializer.Serialize(output, report, new JsonSerializerOptions { WriteIndented = true });
            output.Flush(flushToDisk: true);
        }
        File.Move(stage, path, overwrite: true);
        Console.Error.WriteLine($"[Brrr 1.2] {status}, {Seconds(tick):F0}s active, {_terminalStatuses.Values.Sum()} terminal requests, {_physicalBuilds} native builds. {path}");
    }

    private sealed record BatchInventory(string Source, HashSet<string> UnmatchedRequests, HashSet<string> Encodings);

    private void ObserveIssuanceReadiness(JsonElement evt, JsonElement outcome, long requiredBytes)
    {
        if (!_batchInventories.TryGetValue(ReadLong(evt, "batch"), out var batch) ||
            ReadString(evt, "correlation") is not { } request ||
            ReadString(outcome, "sourceSha256") != batch.Source ||
            !outcome.TryGetProperty("encodingDemands", out var demands) || demands.ValueKind != JsonValueKind.Array)
            return;

        long unchanged = ReadLong(outcome, "unchangedSourceBytes");
        long demanded = 0;
        long ready = unchanged;
        foreach (var demand in demands.EnumerateArray())
        {
            long bytes = ReadLong(demand, "bytes");
            demanded += bytes;
            if (ReadString(demand, "contract") is { } contract && batch.Encodings.Contains(contract))
                ready += bytes;
        }
        if (requiredBytes <= 0 || requiredBytes != unchanged + demanded || !batch.UnmatchedRequests.Remove(request))
            return;
        _issuanceReadinessObservations++;
        _issuanceReadyBytes += ready;
        _issuanceRequiredBytes += requiredBytes;
    }

    private object ReadSegments(DateTimeOffset ended, long tick)
    {
        var prior = new List<(DateTimeOffset Start, DateTimeOffset End, double Active)>();
        var committed = new HashSet<string>(_committed, StringComparer.Ordinal);
        var fresh = new HashSet<string>(_freshMeasurements, StringComparer.Ordinal);
        if (_inputIdentity != null)
        {
            foreach (string file in Directory.EnumerateFiles(campaignDirectory, "*.metrics.json"))
            {
                try
                {
                    using var document = JsonDocument.Parse(File.ReadAllText(file));
                    var segment = document.RootElement;
                    if (ReadString(segment, "run") == run || ReadString(segment, "campaign") != campaign ||
                        ReadString(segment, "inputIdentity") != _inputIdentity)
                        continue;
                    if (!segment.TryGetProperty("startedUtc", out var first) || !first.TryGetDateTimeOffset(out var start) ||
                        !segment.TryGetProperty("updatedUtc", out var last) || !last.TryGetDateTimeOffset(out var end) ||
                        !segment.TryGetProperty("activeElapsedSeconds", out var active) || !active.TryGetDouble(out double seconds) ||
                        start > end || end > ended || seconds < 0)
                        continue;
                    prior.Add((start, end, seconds));
                    AddIdentities(segment, "committed", committed);
                    AddIdentities(segment, "freshMeasurements", fresh);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
                {
                    // An unavailable older snapshot cannot contribute counts.
                }
            }
        }

        var segments = prior.Append((Start: started, End: ended, Active: Seconds(tick))).OrderBy(x => x.Start).ToArray();
        DateTimeOffset latestEnd = segments[0].End;
        double inactive = 0;
        bool overlaps = false;
        foreach (var segment in segments.Skip(1))
        {
            if (segment.Start < latestEnd)
                overlaps = true;
            else
                inactive += (segment.Start - latestEnd).TotalSeconds;
            if (segment.End > latestEnd)
                latestEnd = segment.End;
        }
        return new
        {
            observedSegments = segments.Length,
            totalWallSeconds = (latestEnd - segments[0].Start).TotalSeconds,
            activeSeconds = overlaps ? (double?)null : segments.Sum(segment => segment.Active),
            betweenSegmentsSeconds = overlaps ? (double?)null : inactive,
            overlaps,
            distinctCommittedEvidence = committed.Count,
            distinctFreshEvidence = fresh.Count,
            recoveryBoundary = "Previous segments contribute their last durable report. Use the benchmark database and evidence files to recover scores committed after that report.",
        };
    }

    private static void AddIdentities(JsonElement segment, string name, HashSet<string> target)
    {
        if (segment.TryGetProperty(name, out var values) && values.ValueKind == JsonValueKind.Array)
            foreach (var value in values.EnumerateArray())
                if (value.ValueKind == JsonValueKind.String && value.GetString() is string id)
                    target.Add(id);
    }

    private void IntegrateScheduler(long tick)
    {
        // Trace completion from parallel workers can arrive out of order.
        long interval = Math.Max(0, tick - _schedulerTick);
        _gpuLeaseTicks += interval * _gpuLeases;
        if (_readyDepth > 0)
            _readyQueueTicks += interval;
        _schedulerTick = Math.Max(tick, _schedulerTick);
    }

    private static void Increment(Dictionary<string, int> counts, string key) =>
        counts[key] = counts.GetValueOrDefault(key) + 1;

    private static double Seconds(long ticks) => (double)ticks / Stopwatch.Frequency;
    private static bool ReadBool(JsonElement value, string name) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(name, out var element) &&
        element.ValueKind == JsonValueKind.True;
    private static long ReadLong(JsonElement value, string name) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(name, out var element) &&
        element.ValueKind == JsonValueKind.Number && element.TryGetInt64(out long result) ? result : 0;
    private static string? ReadString(JsonElement value, string name) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(name, out var element) &&
        element.ValueKind == JsonValueKind.String ? element.GetString() : null;

    private static object Samples(List<double> values)
    {
        var sorted = values.Order().ToArray();
        return new
        {
            count = sorted.Length,
            sum = sorted.Sum(),
            p50 = sorted.Length == 0 ? (double?)null : sorted[(sorted.Length - 1) / 2],
            p95 = sorted.Length == 0 ? (double?)null : sorted[(int)Math.Ceiling(.95 * sorted.Length) - 1],
        };
    }
}
