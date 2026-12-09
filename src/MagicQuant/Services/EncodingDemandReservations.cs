namespace MagicQuant.Services;

/// <summary>Atomically claims an exact set of encoder contracts until their publication completes.</summary>
internal sealed class EncodingDemandReservations
{
    private readonly object _gate = new();
    private readonly HashSet<string> _active = new(StringComparer.Ordinal);
    private TaskCompletionSource _changed = NewSignal();

    private static TaskCompletionSource NewSignal() =>
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    internal async Task<IDisposable> AcquireAsync(IEnumerable<string> contracts, CancellationToken ct)
    {
        string[] keys = contracts.Distinct(StringComparer.Ordinal).ToArray();
        while (true)
        {
            Task changed;
            lock (_gate)
            {
                ct.ThrowIfCancellationRequested();
                if (!keys.Any(_active.Contains))
                {
                    _active.UnionWith(keys);
                    return new Lease(this, keys);
                }
                changed = _changed.Task;
            }
            await changed.WaitAsync(ct);
        }
    }

    private sealed class Lease(EncodingDemandReservations owner, string[] keys) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return;
            TaskCompletionSource changed;
            lock (owner._gate)
            {
                owner._active.ExceptWith(keys);
                changed = owner._changed;
                owner._changed = NewSignal();
            }
            changed.TrySetResult();
        }
    }
}
