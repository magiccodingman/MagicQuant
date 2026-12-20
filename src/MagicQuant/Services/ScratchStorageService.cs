using System.Text.Json;
using System.Diagnostics;
using MagicQuant.Helpers;
using MQ.DB;

namespace MagicQuant.Services;

public enum ScratchArtifactKind
{
    QuantizedSample,
    PureQ8Probe,
    ExternalBaselineRebuild,
    ExternalBaselineNormalizedSample,
    ExportTemp,
    MetadataRead,
    Other
}

public sealed class ScratchArtifactLease : IAsyncDisposable
{
    private readonly Func<ScratchArtifactLease, ValueTask> _dispose;
    private readonly Action? _releaseWriter;
    private readonly long _reservationBytes;
    private readonly Action? _published;
    private int _disposed;
    private int _writerReleased;
    private readonly Stopwatch _lifetime = Stopwatch.StartNew();

    internal ScratchArtifactLease(
        Guid leaseId,
        ScratchArtifactKind kind,
        string scratchRoot,
        string leaseDirectory,
        string ggufPath,
        string primaryLogPath,
        Func<ScratchArtifactLease, ValueTask> dispose,
        double waitMilliseconds = 0,
        Action? releaseWriter = null,
        long reservationBytes = 0, Action? published = null)
    {
        LeaseId = leaseId;
        Kind = kind;
        ScratchRoot = scratchRoot;
        LeaseDirectory = leaseDirectory;
        GgufPath = ggufPath;
        PrimaryLogPath = primaryLogPath;
        OwnsGgufLifecycle = true;
        _dispose = dispose;
        WaitMilliseconds = waitMilliseconds;
        _releaseWriter = releaseWriter;
        _reservationBytes = reservationBytes;
        _published = published;
    }

    public Guid LeaseId { get; }
    public ScratchArtifactKind Kind { get; }
    public string ScratchRoot { get; }
    public string LeaseDirectory { get; }
    public string GgufPath { get; }
    public string PrimaryLogPath { get; }
    public bool OwnsGgufLifecycle { get; private set; }
    public double WaitMilliseconds { get; }

    public void PreserveOutput()
    {
        if (_releaseWriter != null || _published != null)
            throw new InvalidOperationException("An overlapping scratch lease cannot preserve its output.");
        OwnsGgufLifecycle = false;
    }

    internal async Task PublishForEvaluationAsync(CancellationToken ct)
    {
        if (_releaseWriter == null && _published == null)
            return;
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        await using (var artifact = new FileStream(GgufPath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            var magic = new byte[4];
            if (artifact.Length < 24 || artifact.Length > _reservationBytes ||
                await artifact.ReadAtLeastAsync(magic, magic.Length, false, ct) != magic.Length ||
                !magic.AsSpan().SequenceEqual("GGUF"u8))
                throw new InvalidDataException("Scratch artifact is incomplete or exceeds its storage reservation.");
        }
        ct.ThrowIfCancellationRequested();
        _published?.Invoke();
        ReleaseWriter();
    }

    internal void ReleaseWriter()
    {
        if (Interlocked.Exchange(ref _writerReleased, 1) == 0)
            _releaseWriter?.Invoke();
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        _lifetime.Stop();
        var cleanup = Stopwatch.StartNew();
        try { await _dispose(this); }
        finally
        {
            cleanup.Stop();
            // Observability only: root ownership and cleanup ordering are unchanged.
            try
            {
                await BenchmarkEvidenceService.AtomicWriteAsync(PrimaryLogPath + ".scratch-timing.json", new
                {
                    LeaseId, Kind = Kind.ToString(), ScratchRoot, WaitMilliseconds,
                    ArtifactLifetimeMilliseconds = _lifetime.Elapsed.TotalMilliseconds,
                    CleanupMilliseconds = cleanup.Elapsed.TotalMilliseconds,
                    Preserved = !OwnsGgufLifecycle
                });
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // A timing write must not hide the real processing/cleanup outcome.
            }
        }
    }
}

public sealed class ScratchStorageService
{
    private const string ScratchFolderName = ".MagicQuant_tmp";
    // Allow for the precision of process start times across platforms.
    private static readonly TimeSpan ProcessStartTolerance = TimeSpan.FromSeconds(2);
    private static readonly DateTime ProcessStartedUtc = GetCurrentProcessStartUtc();
    private readonly ModelArtifactPathService? _paths;
    private readonly string _modelNamespace;
    private readonly string _quantLogDir;
    private readonly IReadOnlyList<string> _roots;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, SemaphoreSlim> DeviceWriters = new();
    private readonly SemaphoreSlim[] _rootLocks;
    private readonly string[] _deviceKeys;
    private readonly int _writerCapacity;
    private readonly SemaphoreSlim _availableRoots;
    private readonly SemaphoreSlim _overlapResidents = new(2, 2);
    private int _cursor = -1;

    public ScratchStorageService(ModelArtifactPathService? paths = null)
        : this(paths, ScratchDeviceIdentity.Resolve)
    {
    }

    internal ScratchStorageService(ModelArtifactPathService? paths, Func<string, string> resolveDevice)
    {
        _paths = paths;
        _modelNamespace = paths?.ScratchModelNamespace ?? "global";
        _quantLogDir = paths?.QuantizationLogsDir ?? Path.Combine(Cache.MagicQuantDirectory ?? Path.GetTempPath(), "Logs", "Quantization");
        var configured = Cache.ScratchRoots ?? [];

        var fallbackRoot = paths != null
            ? Path.Combine(paths.ModelMagicQuantDirectory, ScratchFolderName)
            : Path.Combine(Cache.MagicQuantDirectory ?? Path.GetTempPath(), ScratchFolderName);

        _roots = configured.Count == 0
            ? [fallbackRoot]
            : configured.Select(x => Path.GetFullPath(x)).ToList();

        _deviceKeys = _roots.Select(resolveDevice).ToArray();
        _rootLocks = _deviceKeys.Select(id => DeviceWriters.GetOrAdd(id, _ => new SemaphoreSlim(1, 1))).ToArray();
        _writerCapacity = _deviceKeys.Distinct(StringComparer.Ordinal).Count();
        _availableRoots = new SemaphoreSlim(_writerCapacity, _writerCapacity);
    }

    public int WriterCapacity => _writerCapacity;
    public IReadOnlyList<string> ConfiguredScratchRoots => _roots;

    public async Task<ScratchArtifactLease> AcquireAsync(
        ScratchArtifactKind kind,
        string artifactBaseName,
        string extension = ".gguf",
        CancellationToken ct = default,
        long reservationBytes = 0, long capacityBudgetBytes = 0)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("queue.scratch");
        var acquisition = Stopwatch.StartNew();
        bool metadataOnly = kind == ScratchArtifactKind.MetadataRead;
        if (metadataOnly && reservationBytes != 0)
            throw new ArgumentException("A metadata lease cannot reserve artifact bytes.", nameof(reservationBytes));
        bool capacity = capacityBudgetBytes > 0 && OperatingSystem.IsLinux();
        if (capacity && (reservationBytes <= 0 || metadataOnly))
            throw new ArgumentException("Capacity-managed scratch requires a positive artifact estimate.", nameof(reservationBytes));
        bool overlap = !capacity && reservationBytes > 0 && _roots.Count == 1;
        bool writerPermit = false;
        if (overlap)
            await _overlapResidents.WaitAsync(ct);
        int rootIndex = -1;
        string? leaseDir = null;
        System.Net.Sockets.Socket? deviceClaim = null;
        ScratchCapacityReservations.Reservation? byteReservation = null;
        try
        {
            ct.ThrowIfCancellationRequested();
            if (metadataOnly)
            {
                rootIndex = (int)((uint)Interlocked.Increment(ref _cursor) % (uint)_roots.Count);
            }
            else if (capacity)
            {
                while (rootIndex < 0)
                {
                    ct.ThrowIfCancellationRequested();
                    int start = (int)((uint)Interlocked.Increment(ref _cursor) % (uint)_roots.Count);
                    bool canEverFit = false;
                    for (int i = 0; i < _roots.Count; i++)
                    {
                        int index = (start + i) % _roots.Count;
                        string candidate = _roots[index];
                        Directory.CreateDirectory(candidate);
                        var drive = new DriveInfo(candidate);
                        if (drive.TotalSize < reservationBytes)
                            continue;
                        canEverFit = true;
                        var ledger = ScratchCapacityReservations.ForDevice(_deviceKeys[index]);
                        if (ledger.TryReserve(reservationBytes, Math.Max(capacityBudgetBytes, reservationBytes),
                            ScratchDeviceIdentity.ResolveVolume(candidate), () => drive.AvailableFreeSpace, out byteReservation))
                        {
                            rootIndex = index;
                            break;
                        }
                    }

                    if (!canEverFit)
                        throw new IOException("No scratch filesystem is large enough for the predicted artifact.");
                    if (rootIndex < 0)
                        await Task.Delay(100, ct);
                }
            }
            else
            {
                await _availableRoots.WaitAsync(ct);
                writerPermit = true;
                while (rootIndex < 0)
                {
                    int start = (Interlocked.Increment(ref _cursor) % _roots.Count + _roots.Count) % _roots.Count;
                    for (int i = 0; i < _roots.Count; i++)
                    {
                        int idx = (start + i) % _roots.Count;
                        if (!_rootLocks[idx].Wait(0))
                            continue;

                        try
                        {
                            if (ScratchDeviceWriterLease.TryAcquire(_deviceKeys[idx], out deviceClaim))
                            {
                                rootIndex = idx;
                                break;
                            }
                        }
                        finally
                        {
                            if (rootIndex < 0)
                                _rootLocks[idx].Release();
                        }
                    }

                    if (rootIndex < 0)
                        await Task.Delay(20, ct);
                }
            }

            var leaseId = Guid.NewGuid();
            string root = _roots[rootIndex];
            string tmpRoot = root.EndsWith(ScratchFolderName, StringComparison.OrdinalIgnoreCase)
                ? root
                : Path.Combine(root, ScratchFolderName);

            if (overlap)
            {
                Directory.CreateDirectory(root);
                // The disk writer claim serializes reservations. Published residents are
                // already reflected in available space and keep their separate resident permit.
                if (reservationBytes > new DriveInfo(root).AvailableFreeSpace)
                    throw new IOException("Insufficient scratch space for the requested artifact reservation.");
            }
            leaseDir = Path.Combine(tmpRoot, _modelNamespace, leaseId.ToString("N"));
            Directory.CreateDirectory(leaseDir);
            Directory.CreateDirectory(_quantLogDir);

            string safeBase = ModelArtifactPathService.MakeSafeFileComponent(artifactBaseName);
            string ggufPath = Path.Combine(leaseDir, safeBase + extension);
            byteReservation?.TrackArtifact(ggufPath);
            string logPath = _paths?.GetQuantizationLogPath(safeBase, leaseId) ?? Path.Combine(_quantLogDir, $"{safeBase}-{leaseId:N}.quantize.log");

            var marker = new
            {
                lease_id = leaseId,
                process_id = Environment.ProcessId,
                process_started_utc = ProcessStartedUtc,
                overlap,
                started_utc = DateTime.UtcNow,
                kind = kind.ToString(),
                artifact_name = artifactBaseName,
                gguf_path = ggufPath
            };
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(leaseDir, "lease.json"), marker, ct);

            trace?.SetOutcome(new { kind = kind.ToString(), rootIndex, reservationBytes, capacityBudgetBytes, leaseId });
            return new ScratchArtifactLease(
                leaseId,
                kind,
                root,
                leaseDir,
                ggufPath,
                logPath,
                async lease =>
                {
                    using var cleanupTrace = MagicQuant.Runtime.PipelineTrace.Begin("scratch.cleanup", lease.LeaseId.ToString());
                    try
                    {
                        if (lease.OwnsGgufLifecycle && Directory.Exists(lease.LeaseDirectory))
                        {
                            long? bytes = LinuxEvidenceFileStamp.AllocatedBytes(lease.GgufPath);
                            await HardDeleteHelper.DeleteDirectoryIfExistsAsync(lease.LeaseDirectory);
                            if (!File.Exists(lease.GgufPath) && bytes is > 0)
                                MagicQuant.Runtime.PipelineTrace.Event("scratch.reclaimed", new { allocatedBytes = bytes });
                        }
                    }
                    finally
                    {
                        byteReservation?.Dispose();
                        if (overlap)
                        {
                            lease.ReleaseWriter();
                            _overlapResidents.Release();
                        }
                        else if (writerPermit)
                            ReleaseRoot(rootIndex, deviceClaim);
                    }
                }, acquisition.Elapsed.TotalMilliseconds,
                overlap ? () => ReleaseRoot(rootIndex, deviceClaim) : null, reservationBytes,
                byteReservation == null ? null : byteReservation.Published);
        }
        catch
        {
            try
            {
                if (leaseDir != null && Directory.Exists(leaseDir))
                    await HardDeleteHelper.DeleteDirectoryIfExistsAsync(leaseDir);
            }
            finally
            {
                byteReservation?.Dispose();
                if (writerPermit && rootIndex >= 0)
                    ReleaseRoot(rootIndex, deviceClaim);
                else if (writerPermit)
                    _availableRoots.Release();
                if (overlap)
                    _overlapResidents.Release();
            }
            throw;
        }
    }

    private void ReleaseRoot(int index, System.Net.Sockets.Socket? deviceClaim)
    {
        deviceClaim?.Dispose();
        _rootLocks[index].Release();
        _availableRoots.Release();
    }

    public async Task CleanupStaleScratchArtifactsAsync(CancellationToken ct = default)
    {
        foreach (var root in _roots)
        {
            ct.ThrowIfCancellationRequested();
            string tmpRoot = root.EndsWith(ScratchFolderName, StringComparison.OrdinalIgnoreCase)
                ? root
                : Path.Combine(root, ScratchFolderName);

            if (!Directory.Exists(tmpRoot))
                continue;

            foreach (var child in Directory.EnumerateDirectories(tmpRoot))
            {
                ct.ThrowIfCancellationRequested();
                // Legacy single-level lease folder support.
                if (IsLeaseDirectory(child))
                {
                    await ReclaimIfAbandonedAsync(child, ct);
                    continue;
                }

                // Leave the namespace in place. An acquirer can create a lease there
                // before publishing its marker, including immediately after enumeration.
                try
                {
                    foreach (var leaseDir in Directory.EnumerateDirectories(child))
                    {
                        ct.ThrowIfCancellationRequested();
                        if (IsLeaseDirectory(leaseDir))
                            await ReclaimIfAbandonedAsync(leaseDir, ct);
                    }
                }
                catch (DirectoryNotFoundException) when (!Directory.Exists(child))
                {
                    // Another cleaner reclaimed this legacy directory.
                }
            }
        }
    }

    private static async Task ReclaimIfAbandonedAsync(string directoryPath, CancellationToken ct)
    {
        if (MayHaveLiveOwner(directoryPath))
            return;

        try
        {
            await HardDeleteHelper.DeleteDirectoryIfExistsAsync(directoryPath, ct);
        }
        catch (DirectoryNotFoundException) when (!Directory.Exists(directoryPath))
        {
            // Another cleaner already reclaimed this lease.
        }
    }

    private static bool IsLeaseDirectory(string directoryPath)
    {
        if (!Directory.Exists(directoryPath))
            return false;

        string name = Path.GetFileName(directoryPath);
        if (!Guid.TryParseExact(name, "N", out _))
            return false;

        return File.Exists(Path.Combine(directoryPath, "lease.json"));
    }

    private static DateTime GetCurrentProcessStartUtc()
    {
        using var process = Process.GetCurrentProcess();
        return process.StartTime.ToUniversalTime();
    }

    private static bool MayHaveLiveOwner(string directoryPath)
    {
        try
        {
            using var marker = JsonDocument.Parse(File.ReadAllText(Path.Combine(directoryPath, "lease.json")));
            var root = marker.RootElement;
            if (root.ValueKind != JsonValueKind.Object ||
                !root.TryGetProperty("process_id", out var id) || id.ValueKind != JsonValueKind.Number ||
                !id.TryGetInt32(out int pid) || pid <= 0)
                return true;

            // Legacy markers may have the lease creation time or only the PID.
            bool hasStart = root.TryGetProperty("process_started_utc", out var start) ||
                root.TryGetProperty("started_utc", out start);
            if (hasStart && (start.ValueKind != JsonValueKind.String || !start.TryGetDateTimeOffset(out _)))
                return true;

            using var process = Process.GetProcessById(pid);
            if (process.HasExited)
                return false;

            return !hasStart ||
                process.StartTime.ToUniversalTime() - start.GetDateTimeOffset().UtcDateTime <= ProcessStartTolerance;
        }
        catch (ArgumentException)
        {
            // The process no longer exists.
            return false;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or
            InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            // An unreadable marker or inaccessible process cannot prove abandonment.
            return true;
        }
    }
}
