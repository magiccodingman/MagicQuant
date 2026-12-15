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

    internal static PipelineTrace OpenProduction(string modelDirectory, string? overridePath)
    {
        if (!string.IsNullOrWhiteSpace(overridePath))
            return new PipelineTrace(overridePath);

        string directory = Path.Combine(modelDirectory, "MagicQuant", "Metrics");
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, $"pipeline-{DateTimeOffset.UtcNow:yyyyMMddTHHmmssfffZ}-{Guid.NewGuid():N}.jsonl");
        return new PipelineTrace(path);
    }

    internal static bool Enabled => Current.Value != null;

    internal static void Event(string name, object outcome)
    {
        if (Current.Value is { } parent)
            parent._trace.Write(new
            {
                eventType = "point", parent = parent.Id, correlation = parent.Correlation,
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

    internal void Complete(string status) => Write(new { eventType = "status", status, tick = Tick() });

    private long Tick() => Stopwatch.GetTimestamp() - _origin;

    private void Write<T>(T value)
    {
        lock (_gate)
        {
            if (_writeFailed)
                return;
            try
            {
                _writer.WriteLine(JsonSerializer.Serialize(new { run = _run, value }));
            }
            catch (IOException)
            {
                _writeFailed = true;
                Console.Error.WriteLine("Pipeline trace stopped because its output could not be written.");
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
            _start = trace.Tick();
            Current.Value = this;
        }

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
                correlation = _correlation, start = _start, end, outcome = _outcome
            });
        }
    }
}
