using System.Net.Sockets;

namespace MagicQuant.Services;

/// <summary>Serializes byte admission for this process and excludes older disk writers across processes.</summary>
internal sealed class ScratchCapacityReservations(string deviceKey)
{
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, ScratchCapacityReservations> Devices = new();

    internal static ScratchCapacityReservations ForDevice(string key) =>
        Devices.GetOrAdd(key, static device => new ScratchCapacityReservations(device));

    internal static long BudgetForSource(long sourceBytes, decimal multiplier) =>
        checked((long)decimal.Ceiling(sourceBytes * multiplier));

    internal static async Task<Reservation> AcquireStagingAsync(
        string stage, long estimate, long budget, CancellationToken ct)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(stage))!;
        var drive = new DriveInfo(directory);
        if (estimate > drive.TotalSize)
            throw new IOException("The estimated staging output cannot fit on its destination filesystem.");

        var ledger = ForDevice(ScratchDeviceIdentity.Resolve(directory));
        string volume = ScratchDeviceIdentity.ResolveVolume(directory);
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            if (ledger.TryReserve(estimate, Math.Max(estimate, budget), volume, () => drive.AvailableFreeSpace, out var reservation))
            {
                reservation!.TrackArtifact(stage);
                return reservation;
            }
            await Task.Delay(100, ct);
        }
    }

    private readonly object _gate = new();
    private readonly List<Reservation> _active = [];
    private Socket? _deviceClaim;

    internal bool TryReserve(long bytes, long budget, string volume, Func<long> readAvailable,
        out Reservation? reservation)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bytes);
        ArgumentOutOfRangeException.ThrowIfLessThan(budget, bytes);
        lock (_gate)
        {
            reservation = null;
            // Simultaneous services must respect the smallest active device budget.
            long allowed = _active.Count == 0 ? budget : Math.Min(budget, _active.Min(x => x.Budget));
            long reserved = _active.Sum(x => x.Bytes);
            if (reserved > allowed || bytes > allowed - reserved)
                return false;

            bool first = _active.Count == 0;
            if (first && !ScratchDeviceWriterLease.TryAcquire(deviceKey, out _deviceClaim))
                return false;
            try
            {
                long outstanding = _active.Where(x => x.Volume == volume).Sum(x => x.Outstanding);
                long available = readAvailable();
                if (available < outstanding || bytes > available - outstanding)
                    return false;
                reservation = new Reservation(this, bytes, budget, volume);
                _active.Add(reservation);
                return true;
            }
            finally
            {
                if (first && reservation == null)
                    ReleaseDevice();
            }
        }
    }

    private void ReleaseDevice()
    {
        _deviceClaim?.Dispose();
        _deviceClaim = null;
    }

    internal sealed class Reservation(ScratchCapacityReservations owner, long bytes, long budget, string volume)
        : IDisposable
    {
        private string? _artifactPath;
        private bool _published;
        internal long Outstanding => _published ? 0 : Bytes -
            Math.Min(Bytes, _artifactPath == null ? 0 : LinuxEvidenceFileStamp.AllocatedBytes(_artifactPath) ?? 0);
        internal long Bytes { get; } = bytes;
        internal long Budget => budget;
        internal string Volume => volume;

        internal void TrackArtifact(string path)
        {
            lock (owner._gate)
                _artifactPath = path;
        }

        // Once published, filesystem free space already includes the file.
        // The reserved cap remains charged until all readers finish and cleanup runs.
        internal void Published()
        {
            lock (owner._gate)
                _published = true;
        }

        public void Dispose()
        {
            lock (owner._gate)
            {
                if (owner._active.Remove(this) && owner._active.Count == 0)
                    owner.ReleaseDevice();
            }
        }
    }
}
