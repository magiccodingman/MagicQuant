using System.Diagnostics;
using System.Text.Json;

namespace MagicQuant.Runtime;

/// <summary>Production process-local trace. Values are explicit and exclude command lines and model inputs.</summary>
internal sealed class PipelineTrace : IDisposable
{
    private static readonly AsyncLocal<Span?> Current = new();
    private readonly StreamWriter _writer;
    private readonly object _gate = new();
    private readonly long _origin = Stopwatch.GetTimestamp();
    private readonly string _run = Guid.NewGuid().ToString("N");
    private long _next;
    private bool _writeFailed;
    private ProductionPerformanceReport? _metrics;

    private PipelineTrace(string path)
    {
        _writer = new StreamWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read))
        {
            AutoFlush = true
        };
        Write(new { eventType = "run", schema = 1, utc = DateTimeOffset.UtcNow, frequency = Stopwatch.Frequency, origin = _origin });
    }

    internal static PipelineTrace? Open(string? path) =>
        string.IsNullOrWhiteSpace(path) ? null : new PipelineTrace(path);

    internal static PipelineTrace OpenProduction(string modelDirectory, string? overridePath, string campaign)
    {
        string directory = Path.Combine(modelDirectory, "MagicQuant", "Metrics", campaign);
        Directory.CreateDirectory(directory);
        var started = DateTimeOffset.UtcNow;
        string path = string.IsNullOrWhiteSpace(overridePath)
            ? Path.Combine(directory, $"pipeline-{started:yyyyMMddTHHmmssfffZ}-{Guid.NewGuid():N}.jsonl")
            : Path.GetFullPath(overridePath);
        var trace = new PipelineTrace(path);
        trace._metrics = new ProductionPerformanceReport(path, directory, campaign, trace._run, started);
        trace.Write(new { eventType = "campaign", campaign, startedUtc = started });
        return trace;
    }

    internal static bool Enabled => Current.Value != null;
    internal static string? CampaignIdentity => Current.Value?._trace._metrics?.InputIdentity;
    internal static string? CandidateIdentity => Current.Value?.Correlation;

    internal static void RestoreBenchmarkCommit(string evidence, string request, bool fresh)
    {
        if (Current.Value is not { } active)
            return;
        lock (active._trace._gate)
            active._trace._metrics?.RestoreBenchmarkCommit(evidence, request, fresh);
    }

    internal static void Event(string name, object outcome)
    {
        if (Current.Value is { } parent)
            parent._trace.Write(new
            {
                eventType = "point", parent = parent.Id, correlation = parent.Correlation, batch = parent.Batch,
                name, tick = parent._trace.Tick(), outcome,
            });
    }


    internal Span BeginRoot() => new(this, null, "pipeline", null);
    internal static Span? Begin(string name, string? correlation = null) =>
        Current.Value is { } parent ? new Span(parent._trace, parent, name, correlation) : null;

    internal static Task<T> MeasureAsync<T>(string name, Func<Task<T>> action) =>
        Enabled ? MeasureCoreAsync(name, action) : action();

    private static async Task<T> MeasureCoreAsync<T>(string name, Func<Task<T>> action)
    {
        using var span = Begin(name);
        return await action();
    }

    internal void Complete(string status)
    {
        Write(new { eventType = "status", status, tick = Tick() });
        try { _metrics?.Publish(status, Tick()); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"Could not publish the final performance report: {ex.Message}");
        }
    }

    private long Tick() => Stopwatch.GetTimestamp() - _origin;

    private void Write<T>(T value)
    {
        lock (_gate)
        {
            if (_writeFailed)
                return;
            var evt = JsonSerializer.SerializeToElement(value);
            try
            {
                _writer.WriteLine(JsonSerializer.Serialize(new { run = _run, value = evt }));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                _writeFailed = true;
                Console.Error.WriteLine("Pipeline trace stopped because its output could not be written.");
                return;
            }
            try { _metrics?.Observe(evt); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"Could not publish the performance snapshot: {ex.Message}");
            }
        }
    }

    public void Dispose()
    {
        try { _writer.Dispose(); }
        catch (IOException) { Console.Error.WriteLine("Pipeline trace could not be closed cleanly."); }
    }

    internal sealed class Span : IDisposable
    {
        internal readonly PipelineTrace _trace;
        private readonly Span? _parent;
        private readonly string _name;
        private readonly string? _correlation;
        private readonly long _id;
        private readonly long _start;
        private object? _outcome;

        internal Span(PipelineTrace trace, Span? parent, string name, string? correlation)
        {
            _trace = trace;
            _parent = parent;
            _name = name;
            _correlation = correlation ?? parent?._correlation;
            _id = Interlocked.Increment(ref trace._next);
            Batch = name == "candidate.batch" ? _id : parent?.Batch;
            _start = trace.Tick();
            Current.Value = this;
        }

        internal long? Batch { get; }
        internal long Id => _id;
        internal string? Correlation => _correlation;

        internal void SetOutcome(object outcome) => _outcome = outcome;

        public void Dispose()
        {
            long end = _trace.Tick();
            Current.Value = _parent;
            _trace.Write(new
            {
                eventType = "span", id = _id, parent = _parent?._id, name = _name,
                correlation = _correlation, batch = Batch, start = _start, end, outcome = _outcome
            });
        }
    }
}
