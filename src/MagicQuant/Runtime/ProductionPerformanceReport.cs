using System.Diagnostics;
using System.Text.Json;

namespace MagicQuant.Runtime;

/// <summary>Summarizes durable process telemetry without assuming that evaluator leases are useful GPU work.</summary>
internal sealed class ProductionPerformanceReport(string tracePath, string campaignDirectory, string campaign, string run, DateTimeOffset started)
{
    private readonly CampaignRequestJournal _requestJournal = new(campaignDirectory, run, started);
    private static readonly long WindowTicks = 20 * Stopwatch.Frequency;
    private readonly SortedDictionary<long, ReadinessWindow> _windows = new();
    private readonly Dictionary<string, ReleaseObservation> _activeReleases = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Queue<long>> _releaseHistory = new(StringComparer.Ordinal);
    private readonly List<double> _releaseForecastErrors = [];
    private int _releaseForecasts;
    private readonly Dictionary<(long Batch, string Candidate), PreparationObservation> _actionable = new();
    private readonly Dictionary<string, Queue<long>> _preparationHistory = new(StringComparer.Ordinal);
    private readonly List<double> _actionablePreparationSeconds = [];
    private readonly List<double> _preparationForecastErrors = [];
    private readonly List<double> _readyEvaluatorQueueSeconds = [];
    private long _encodingDemandBytes;
    private long _encodingDemandContracts;
    private double _nativeEncodingSeconds;
    private int _encodingDemandObservations;
    private int _preparationForecasts;
    private long _nextReport = 60 * Stopwatch.Frequency;
    private long _discoveryReady = -1;
    private long _finalization = -1;
    private long _review = -1;
    private long _reviewReleased = -1;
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

    internal string? InputIdentity => _inputIdentity == null ? null :
        MagicQuant.Services.BenchmarkEvidenceService.HashJson(new { campaign, inputs = _inputIdentity });

    internal void RestoreBenchmarkCommit(string evidence, string request, bool fresh) =>
        _requestJournal.RestoreCommit(evidence, request, fresh);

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
            case "brrr.owner-review-ready":
                _review = tick;
                Publish("awaiting-owner", tick);
                return;
            case "brrr.owner-review-released": _reviewReleased = tick; break;
            case "brrr.startup-inventory":
                _startupPayloadBytes = ReadLong(outcome, "encodedBytes");
                _startupPayloadTensors = (int)ReadLong(outcome, "encodedTensors");
                break;
            case "gpu.scheduler":
                IntegrateScheduler(tick);
                _gpuLeases = (int)ReadLong(outcome, "activeGpuLeases");
                _readyDepth = (int)ReadLong(outcome, "readyDepth");
                ObserveReleaseForecast(outcome, tick);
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
            case "brrr.batch-actionable":
                ObserveActionable(evt, outcome, tick);
                break;
            case "candidate.batch":
                long batchId = ReadLong(evt, "batch");
                _batchInventories.Remove(batchId);
                foreach (var key in _actionable.Keys.Where(key => key.Batch == batchId).ToArray())
                    _actionable.Remove(key);
                break;
            case "queue.gpu":
                if (ReadBool(outcome, "UsesGpu"))
                {
                    _readyEvaluatorQueueSeconds.Add(duration);
                    ObservePrepared(evt);
                }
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
                    if (fresh && _freshMeasurements.Add(identity) && DiscoveryWindow(tick) is { } scoredWindow)
                        scoredWindow.FreshScores++;
                    _requestJournal.Commit(identity, fresh);
                }
                break;
            case "graph.calibrated-fallback":
                Increment(_fallbacks, ReadString(outcome, "reason") ?? "unrecorded");
                _uncoveredReadiness++;
                if (DiscoveryWindow(tick) is { } unsupportedWindow)
                    unsupportedWindow.UnresolvedRoutes++;
                break;
            case "inventory.retain-unique-payloads":
                _newEncodedBytes += ReadLong(outcome, "uniqueEncodedBytes");
                _duplicateBytesAvoided += ReadLong(outcome, "duplicateBytesAvoided");
                _durableGrowth += ReadLong(outcome, "retainedBytes");
                break;
            case "brrr.calibrated-readiness":
                _readinessObservations++;
                long bytes = ReadLong(outcome, "requiredLogicalBytes");
                long unreadyBytes = ReadLong(outcome, "unresolvedEncodingBytes");
                _requiredBytes += bytes;
                _readyBytes += bytes - unreadyBytes;
                if (DiscoveryWindow(tick) is { } readinessWindow)
                {
                    readinessWindow.ObservedRequests++;
                    readinessWindow.RequiredBytes += bytes;
                    readinessWindow.UnreadyBytes += unreadyBytes;
                }
                _requiredContracts += ReadLong(outcome, "requiredEncodingContracts");
                _readyContracts += ReadLong(outcome, "readyEncodingContracts");
                ObserveIssuanceReadiness(evt, outcome, bytes);
                break;
            case "brrr.calibrated-demand":
                _encodingDemandObservations++;
                _encodingDemandBytes += ReadLong(outcome, "logicalEncodingBytes");
                _encodingDemandContracts += ReadLong(outcome, "encodingContracts");
                break;
            case "encoding.calibrated-batch":
                _encodingSeconds.Add(duration);
                if (outcome.ValueKind == JsonValueKind.Object && outcome.TryGetProperty("native", out var native) &&
                    native.ValueKind == JsonValueKind.Object && native.TryGetProperty("tensors", out var tensors) &&
                    tensors.ValueKind == JsonValueKind.Array)
                    _nativeEncodingSeconds += tensors.EnumerateArray().Sum(tensor => ReadLong(tensor, "encodeNs")) / 1e9;
                break;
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
        long reviewWait = _review >= 0 ? Math.Max(0, (_reviewReleased >= 0 ? _reviewReleased : tick) - _review) : 0;
        long activeTicks = tick - reviewWait;
        var totals = ReadSegments(ended, activeTicks);
        long completeWindows = _discoveryReady >= 0 ? Math.Max(0, discoveryEnd - _discoveryReady) / WindowTicks : 0;
        var readinessWindows = _windows.Select(entry => new
        {
            index = entry.Key,
            startSecondsFromDiscovery = Seconds(entry.Key * WindowTicks),
            complete = entry.Key < completeWindows,
            entry.Value.ObservedRequests,
            entry.Value.RequiredBytes,
            entry.Value.UnreadyBytes,
            entry.Value.UnresolvedRoutes,
            entry.Value.FreshScores,
            sustainedHighReadiness = entry.Key < completeWindows && new[] { entry.Key - 2, entry.Key - 1, entry.Key }
                .All(index => _windows.TryGetValue(index, out var sample) && sample.AllBytesReady),
        }).ToArray();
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
            elapsedSeconds = Seconds(tick),
            activeElapsedSeconds = Seconds(activeTicks),
            startupSeconds = Seconds(_discoveryReady >= 0 ? _discoveryReady : tick),
            discoverySeconds = _discoveryReady >= 0 ? Seconds(Math.Max(0, discoveryEnd - _discoveryReady)) : (double?)null,
            finalizationSeconds = _finalization >= 0 ? Seconds(Math.Max(0, (_review >= 0 ? _review : tick) - _finalization)) : (double?)null,
            ownerReviewWaitSeconds = _review >= 0 ? Seconds(reviewWait) : (double?)null,
            exportAfterReviewSeconds = _reviewReleased >= 0 ? Seconds(Math.Max(0, tick - _reviewReleased)) : (double?)null,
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
            preparationDemand = new
            {
                actionableToEvaluatorReadySeconds = Samples(_actionablePreparationSeconds),
                readyToAdmissionSeconds = Samples(_readyEvaluatorQueueSeconds),
                forecastsIssued = _preparationForecasts,
                forecastAbsoluteErrorSeconds = Samples(_preparationForecastErrors),
                encodingDemandObservations = _encodingDemandObservations,
                encodingDemandBytes = _encodingDemandBytes,
                encodingDemandContracts = _encodingDemandContracts,
                nativeEncoderWallSeconds = _nativeEncodingSeconds,
                scope = "Preparation includes any worker wait before evaluator readiness. Encoding demand is measured after in-flight deduplication. Prospective estimates use recent observations from the same pipeline stage, with no claim of workload equivalence.",
            },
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
            discoveryReadinessWindows = readinessWindows,
            matureReadiness = new
            {
                completeWindows,
                observedWindows = readinessWindows.Count(window => window.complete),
                sustainedHighReadinessWindows = readinessWindows.Count(window => window.sustainedHighReadiness),
                windowSeconds = Seconds(WindowTicks),
                rule = "Three consecutive complete windows with observed requests, 100% first-lookup byte readiness and no unresolved routes.",
            },
            scheduler = new { gpuLeaseSeconds = Seconds(_gpuLeaseTicks), readyQueueWallSeconds = Seconds(_readyQueueTicks),
                observedScorerInvocations = _scorerInvocations, scorerProcessSeconds = _scorerSeconds },
            runwayForecast = new
            {
                issued = _releaseForecasts,
                validatedAbsoluteErrorSeconds = Samples(_releaseForecastErrors),
                scope = "Single-device single-lease release-time prediction from recent same-profile and reservation observations. Includes loading and teardown. It does not predict eligible replacement capacity.",
            },
            unavailable = new Dictionary<string, string>
            {
                ["usefulGpuDutyCycle"] = "Native evaluator process time includes load, CPU work and teardown.",
                ["saturationEfficiency"] = "Queue and preparation samples do not establish continuously feasible replacement capacity or useful accelerator work.",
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
        Console.Error.WriteLine($"[Brrr 1.2] {status}, {Seconds(activeTicks):F0}s active, {_terminalStatuses.Values.Sum()} terminal requests, {_physicalBuilds} native builds. {path}");
    }

    private sealed record PreparationObservation(string Stage, long ActionableAt, long? PredictedReadyAt);

    private void ObserveActionable(JsonElement evt, JsonElement outcome, long tick)
    {
        long batch = ReadLong(evt, "batch");
        if (batch <= 0 || ReadString(outcome, "stage") is not { } stage ||
            !outcome.TryGetProperty("candidates", out var candidates) || candidates.ValueKind != JsonValueKind.Array)
            return;

        long? estimate = _preparationHistory.TryGetValue(stage, out var samples) && samples.Count >= 3
            ? samples.Order().ElementAt(samples.Count / 2) : null;
        foreach (var candidate in candidates.EnumerateArray().Select(item => item.GetString()!)
                     .GroupBy(key => key, StringComparer.Ordinal).Where(group => group.Count() == 1))
        {
            if (_actionable.TryAdd((batch, candidate.Key), new PreparationObservation(stage, tick, tick + estimate)) &&
                estimate.HasValue)
                _preparationForecasts++;
        }
    }

    private void ObservePrepared(JsonElement evt)
    {
        if (ReadString(evt, "correlation") is not { } candidate ||
            !_actionable.Remove((ReadLong(evt, "batch"), candidate), out var observation))
            return;
        long ready = ReadLong(evt, "start");
        if (ready < observation.ActionableAt)
            return;

        long duration = ready - observation.ActionableAt;
        _actionablePreparationSeconds.Add(Seconds(duration));
        if (observation.PredictedReadyAt is long predicted)
            _preparationForecastErrors.Add(Seconds(Math.Abs(ready - predicted)));
        if (!_preparationHistory.TryGetValue(observation.Stage, out var samples))
            _preparationHistory[observation.Stage] = samples = new Queue<long>();
        samples.Enqueue(duration);
        if (samples.Count > 8)
            samples.Dequeue();
    }

    private sealed record ReleaseObservation(string Bucket, long Start, long? Forecast);

    private void ObserveReleaseForecast(JsonElement outcome, long tick)
    {
        if (_gpuLeases > 1)
            _activeReleases.Clear();
        if (!ReadBool(outcome, "usesGpu") || ReadString(outcome, "leaseId") is not { } lease ||
            !outcome.TryGetProperty("devices", out var devices) || devices.GetArrayLength() != 1)
            return;

        switch (ReadString(outcome, "action"))
        {
            case "dispatch" when _gpuLeases == 1:
                // Avoid comparing admission based on incompatible or unknown model footprints.
                long bytes = ReadLong(outcome, "requestedVramBytes");
                if (bytes <= 0)
                    return;
                string bucket = $"{devices[0].GetInt32()}/{ReadString(outcome, "profile")}/{bytes}";
                long? forecast = null;
                if (_releaseHistory.TryGetValue(bucket, out var history) && history.Count >= 3)
                {
                    forecast = tick + history.Order().ElementAt(history.Count / 2);
                    _releaseForecasts++;
                }
                _activeReleases[lease] = new ReleaseObservation(bucket, tick, forecast);
                break;
            case "finish" when _activeReleases.Remove(lease, out var observed) && tick > observed.Start:
                if (!_releaseHistory.TryGetValue(observed.Bucket, out var samples))
                    _releaseHistory[observed.Bucket] = samples = new Queue<long>();
                samples.Enqueue(tick - observed.Start);
                if (samples.Count > 8)
                    samples.Dequeue();
                if (observed.Forecast is long predicted)
                    _releaseForecastErrors.Add(Seconds(Math.Abs(tick - predicted)));
                break;
        }
    }

    private sealed class ReadinessWindow
    {
        public int ObservedRequests;
        public int UnresolvedRoutes;
        public int FreshScores;
        public long RequiredBytes;
        public long UnreadyBytes;

        public bool AllBytesReady => ObservedRequests > 0 && RequiredBytes > 0 && UnreadyBytes == 0 && UnresolvedRoutes == 0;
    }

    private ReadinessWindow? DiscoveryWindow(long tick)
    {
        if (_discoveryReady < 0 || tick < _discoveryReady || (_finalization >= 0 && tick >= _finalization))
            return null;

        long index = (tick - _discoveryReady) / WindowTicks;
        if (!_windows.TryGetValue(index, out var window))
            _windows[index] = window = new ReadinessWindow();
        return window;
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
        _requestJournal.MergeEvidence(committed, fresh);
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
            recoveryBoundary = "Previous segments contribute their last durable timing report. The transaction ledger recovers committed campaign evidence even when the process ended before its next metrics snapshot.",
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
