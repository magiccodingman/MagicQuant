using System.Diagnostics.CodeAnalysis;
using System.Text.Json;

namespace MagicQuant.Services;

internal sealed record GpuProbeSample(
    int Ngl,
    bool Success,
    double SecondsPerPass,
    double ElapsedSeconds);

[method: System.Text.Json.Serialization.JsonConstructor]
internal sealed record BenchmarkSlot(
    int SlotId,
    string ProfileName,
    int[] DeviceIndices,
    int Q8StableNgl,
    IReadOnlyList<GpuProbeSample> ProbeSamples)
{
    public BenchmarkSlot(int slotId, int[] deviceIndices)
        : this(slotId, "default", deviceIndices, 0, [])
    {
    }

    public bool UsesGpu => DeviceIndices.Length > 0;
    public int DeviceCount => DeviceIndices.Length;

    public string DisplayName =>
        UsesGpu
            ? $"{ProfileName}:GPU[{string.Join(",", DeviceIndices)}]"
            : "CPU";

    public IReadOnlyDictionary<string, string>? BuildProcessEnv()
    {
        if (!UsesGpu)
            return null;

        string visible = string.Join(",", DeviceIndices);
        return new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["CUDA_VISIBLE_DEVICES"] = visible,
            ["HIP_VISIBLE_DEVICES"] = visible,
            ["ROCR_VISIBLE_DEVICES"] = visible
        };
    }
}

internal sealed record BenchmarkTopologyProfile(
    string Name,
    IReadOnlyList<BenchmarkSlot> Slots,
    double MeasuredJobsPerSecond,
    double MeasuredSecondsPerPass);

internal static class BenchmarkMeasurementTopology
{
    public static object Describe(BenchmarkTopologyProfile profile) => new
    {
        profile.Name,
        // Preserve dispatch order and the offload limits established by the probe.
        Slots = profile.Slots.Select(slot => new
        {
            slot.SlotId, slot.ProfileName, slot.DeviceIndices, slot.Q8StableNgl
        }).ToArray()
    };
}

internal sealed class BenchmarkTopologyCacheEnvelope
{
    public int Version { get; set; } = 1;
    public int MaxOffloadNgl { get; set; }
    public ulong IndependentMaxModelSizeBytes { get; set; }
    public BenchmarkTopologyCacheProfile Shared { get; set; } = new();
    public BenchmarkTopologyCacheProfile Independent { get; set; } = new();
}

internal sealed class BenchmarkTopologyCacheProfile
{
    public string Name { get; set; } = string.Empty;
    public double MeasuredJobsPerSecond { get; set; }
    public double MeasuredSecondsPerPass { get; set; }
    public List<BenchmarkTopologyCacheSlot> Slots { get; set; } = new();
}

internal sealed class BenchmarkTopologyCacheSlot
{
    public int SlotId { get; set; }
    public int[] DeviceIndices { get; set; } = [];
    public int Q8StableNgl { get; set; }
    public List<GpuProbeSample> ProbeSamples { get; set; } = new();
}

internal static class BenchmarkTopologyCacheCodec
{
    public static string Serialize(
        int maxOffloadNgl,
        ulong independentMaxModelSizeBytes,
        BenchmarkTopologyProfile shared,
        BenchmarkTopologyProfile independent)
    {
        var envelope = new BenchmarkTopologyCacheEnvelope
        {
            MaxOffloadNgl = maxOffloadNgl,
            IndependentMaxModelSizeBytes = independentMaxModelSizeBytes,
            Shared = ToCacheProfile(shared),
            Independent = ToCacheProfile(independent)
        };

        return JsonSerializer.Serialize(envelope);
    }

    public static bool TryDeserialize(
        string json,
        out int maxOffloadNgl,
        out ulong independentMaxModelSizeBytes,
        out BenchmarkTopologyProfile? shared,
        out BenchmarkTopologyProfile? independent)
    {
        maxOffloadNgl = 0;
        independentMaxModelSizeBytes = 0;
        shared = null;
        independent = null;

        try
        {
            var envelope = JsonSerializer.Deserialize<BenchmarkTopologyCacheEnvelope>(json);
            if (envelope == null ||
                envelope.Version != 1 ||
                envelope.MaxOffloadNgl <= 0 ||
                envelope.Shared.Slots.Count == 0)
            {
                return false;
            }

            maxOffloadNgl = envelope.MaxOffloadNgl;
            independentMaxModelSizeBytes = envelope.IndependentMaxModelSizeBytes;
            shared = FromCacheProfile(envelope.Shared);
            independent = FromCacheProfile(envelope.Independent);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static BenchmarkTopologyCacheProfile ToCacheProfile(BenchmarkTopologyProfile profile)
        => new()
        {
            Name = profile.Name,
            MeasuredJobsPerSecond = profile.MeasuredJobsPerSecond,
            MeasuredSecondsPerPass = profile.MeasuredSecondsPerPass,
            Slots = profile.Slots.Select(x => new BenchmarkTopologyCacheSlot
            {
                SlotId = x.SlotId,
                DeviceIndices = x.DeviceIndices,
                Q8StableNgl = x.Q8StableNgl,
                ProbeSamples = x.ProbeSamples.ToList()
            }).ToList()
        };

    private static BenchmarkTopologyProfile FromCacheProfile(BenchmarkTopologyCacheProfile profile)
        => new(
            string.IsNullOrWhiteSpace(profile.Name) ? "cached" : profile.Name,
            profile.Slots.Select(x => new BenchmarkSlot(
                x.SlotId,
                string.IsNullOrWhiteSpace(profile.Name) ? "cached" : profile.Name,
                x.DeviceIndices ?? [],
                x.Q8StableNgl,
                x.ProbeSamples ?? [])).ToList(),
            profile.MeasuredJobsPerSecond,
            profile.MeasuredSecondsPerPass);
}

internal static class BenchmarkGpuPlanner
{
    internal const double DefaultIndependentSpeedupMargin = 1.10d;
    internal const int NearFullOffloadToleranceLayers = 1;

    public static bool ShouldUseIndependentTopology(
        ulong modelSizeBytes,
        ulong independentMaxModelSizeBytes,
        int independentSlotCount,
        bool allowIndependentTopology)
        => allowIndependentTopology &&
           independentMaxModelSizeBytes > 0 &&
           modelSizeBytes > 0 &&
           modelSizeBytes <= independentMaxModelSizeBytes &&
           independentSlotCount > 0;

    public static int ResolveNglForModel(
        ulong q8ModelSizeBytes,
        int q8StableNgl,
        int maxOffloadNgl,
        ulong modelSizeBytes)
    {
        if (q8StableNgl <= 0 || maxOffloadNgl <= 0)
            return 0;
        if (q8ModelSizeBytes == 0 || modelSizeBytes == 0)
            return Math.Min(q8StableNgl, maxOffloadNgl);

        double scaled = Math.Floor(q8StableNgl * (q8ModelSizeBytes / (double)modelSizeBytes));
        return (int)Math.Clamp(scaled, 0d, maxOffloadNgl);
    }

    public static IReadOnlyList<BenchmarkSlot> RankIndependentSlotsForModel(
        IReadOnlyList<BenchmarkSlot> slots,
        ulong q8ModelSizeBytes,
        int maxOffloadNgl,
        ulong modelSizeBytes,
        int nearFullOffloadToleranceLayers = NearFullOffloadToleranceLayers)
    {
        ArgumentNullException.ThrowIfNull(slots);
        if (slots.Count <= 1 || q8ModelSizeBytes == 0 || modelSizeBytes == 0 || maxOffloadNgl <= 0)
            return slots;

        int nearFullThreshold = Math.Max(0, maxOffloadNgl - Math.Max(0, nearFullOffloadToleranceLayers));
        var ranked = slots
            .Select(slot => new
            {
                Slot = slot,
                Ngl = ResolveNglForModel(
                    q8ModelSizeBytes,
                    slot.Q8StableNgl,
                    maxOffloadNgl,
                    modelSizeBytes)
            })
            .ToArray();

        // A weaker device that is at most one layer shy of full offload is the best fit:
        // using it preserves the stronger device for a larger concurrent model. When only
        // one device is close to full offload, prefer that device. Otherwise use the device
        // that can offload the most layers and accept the unavoidable partial-offload tail.
        if (ranked.Any(x => x.Ngl >= nearFullThreshold))
        {
            return ranked
                .OrderByDescending(x => x.Ngl >= nearFullThreshold)
                .ThenBy(x => x.Ngl >= nearFullThreshold ? x.Slot.Q8StableNgl : int.MaxValue)
                .ThenByDescending(x => x.Ngl)
                .ThenBy(x => x.Slot.SlotId)
                .Select(x => x.Slot)
                .ToArray();
        }

        return ranked
            .OrderByDescending(x => x.Ngl)
            .ThenByDescending(x => x.Slot.Q8StableNgl)
            .ThenBy(x => x.Slot.SlotId)
            .Select(x => x.Slot)
            .ToArray();
    }

    public static ulong EstimateIndependentCrossoverBytes(
        ulong q8ModelSizeBytes,
        int maxOffloadNgl,
        double sharedSecondsPerPass,
        IReadOnlyList<BenchmarkSlot> independentSlots,
        double requiredSpeedup = DefaultIndependentSpeedupMargin)
    {
        if (q8ModelSizeBytes == 0 ||
            maxOffloadNgl <= 0 ||
            sharedSecondsPerPass <= 0 ||
            independentSlots.Count < 2 ||
            requiredSpeedup < 1d)
        {
            return 0;
        }

        var models = independentSlots
            .Select(BuildPassTimeModel)
            .ToArray();

        if (models.Any(x => x == null))
            return 0;

        double requiredJobsPerSecond = (1d / sharedSecondsPerPass) * requiredSpeedup;
        const int scanSteps = 1000;

        // Search from largest to smallest so the returned boundary is the first model size
        // where independent workers have a meaningful, not merely noise-level, advantage.
        for (int step = 0; step <= scanSteps; step++)
        {
            double sizeRatio = 1d - (0.8d * step / scanSteps);
            ulong modelSize = (ulong)Math.Max(1d, Math.Floor(q8ModelSizeBytes * sizeRatio));
            double aggregateJobsPerSecond = 0d;

            for (int i = 0; i < independentSlots.Count; i++)
            {
                var slot = independentSlots[i];
                int ngl = ResolveNglForModel(
                    q8ModelSizeBytes,
                    slot.Q8StableNgl,
                    maxOffloadNgl,
                    modelSize);

                double seconds = models[i]!.Value.EstimateSeconds(ngl);
                if (seconds <= 0 || double.IsNaN(seconds) || double.IsInfinity(seconds))
                {
                    aggregateJobsPerSecond = 0d;
                    break;
                }

                aggregateJobsPerSecond += 1d / seconds;
            }

            if (aggregateJobsPerSecond >= requiredJobsPerSecond)
                return modelSize;
        }

        return 0;
    }

    private static PassTimeModel? BuildPassTimeModel(BenchmarkSlot slot)
    {
        var successful = slot.ProbeSamples
            .Where(x => x.Success && x.Ngl > 0 && x.SecondsPerPass > 0)
            .GroupBy(x => x.Ngl)
            .Select(x => new
            {
                Ngl = x.Key,
                Seconds = x.Average(y => y.SecondsPerPass)
            })
            .OrderBy(x => x.Ngl)
            .ToArray();

        if (successful.Length < 2)
            return null;

        double meanX = successful.Average(x => (double)x.Ngl);
        double meanY = successful.Average(x => x.Seconds);
        double denominator = successful.Sum(x => Math.Pow(x.Ngl - meanX, 2));
        if (denominator <= double.Epsilon)
            return null;

        double slope = successful.Sum(x => (x.Ngl - meanX) * (x.Seconds - meanY)) / denominator;
        if (slope >= 0)
            return null;

        double intercept = meanY - slope * meanX;
        double minimumObserved = successful.Min(x => x.Seconds);
        return new PassTimeModel(intercept, slope, Math.Max(0.05d, minimumObserved * 0.55d));
    }

    private readonly record struct PassTimeModel(double Intercept, double Slope, double MinimumSeconds)
    {
        public double EstimateSeconds(int ngl) => Math.Max(MinimumSeconds, Intercept + Slope * ngl);
    }
}

internal sealed record SameDeviceGpuAdmission(string Cohort, int MaximumSlots, ulong ReservedBytes,
    Func<ulong?> ReadAvailableBytes, ulong ReservedHostBytes = 0, Func<ulong?>? ReadAvailableHostBytes = null);

internal static class LiveEvaluatorAdmission
{
    private const ulong GiB = 1024UL * 1024 * 1024;

    internal static SameDeviceGpuAdmission? TryCreate(string placement, string uuid, ulong serializedBytes,
        int hostPressureTargetPercent)
    {
        if (!OperatingSystem.IsLinux() || serializedBytes == 0 || serializedBytes > (ulong.MaxValue - 2 * GiB) / 2)
            return null;
        string device = Path.Combine("/sys/bus/pci/devices", placement);
        // Reserve the entire serialized model, even for partial offload. The
        // remainder covers the standard scorer's compute and context buffers.
        ulong vramReservation = serializedBytes + Math.Max(2 * GiB, serializedBytes / 4);
        ulong hostReservation = 2 * serializedBytes + 2 * GiB;
        return new SameDeviceGpuAdmission(uuid, Math.Max(2, Environment.ProcessorCount), vramReservation,
            ReadAvailable, hostReservation, () => HostEvaluatorBudget.ReadLinuxAvailableBytes(hostPressureTargetPercent));

        ulong? ReadAvailable()
        {
            try
            {
                if (!string.Equals("GPU-" + File.ReadAllText(Path.Combine(device, "unique_id")).Trim(),
                       uuid, StringComparison.OrdinalIgnoreCase) ||
                    !ulong.TryParse(File.ReadAllText(Path.Combine(device, "mem_info_vram_total")), out ulong total) ||
                    !ulong.TryParse(File.ReadAllText(Path.Combine(device, "mem_info_vram_used")), out ulong used) ||
                    used >= total)
                    return null;
                ulong free = total - used;
                ulong margin = Math.Max(GiB, total / 16);
                return free > margin ? free - margin : 0;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }
    }
}

internal sealed class GpuResourceScheduler
{
    private readonly object _sync = new();
    private readonly Dictionary<int, List<SameDeviceGpuAdmission?>> _devices = new();
    private readonly LinkedList<Waiter> _waiters = new();
    private readonly List<SameDeviceGpuAdmission> _hostReservations = new();
    private int _activeGpuLeases;
    private int _activeCpuLeases;

    public ValueTask<GpuResourceLease> AcquireAsync(IReadOnlyList<BenchmarkSlot> candidates,
        CancellationToken ct = default, SameDeviceGpuAdmission? admission = null) =>
        MagicQuant.Runtime.PipelineTrace.Enabled
            ? AcquireTracedAsync(candidates, admission, ct) : AcquireCore(candidates, admission, ct);

    private async ValueTask<GpuResourceLease> AcquireTracedAsync(IReadOnlyList<BenchmarkSlot> candidates,
        SameDeviceGpuAdmission? admission, CancellationToken ct)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("queue.gpu");
        var pending = AcquireCore(candidates, admission, ct);
        bool queued = !pending.IsCompleted;
        var lease = await pending;
        trace?.SetOutcome(new { queued, devices = lease.Slot.DeviceIndices, lease.Slot.UsesGpu });
        return lease;
    }

    private ValueTask<GpuResourceLease> AcquireCore(
        IReadOnlyList<BenchmarkSlot> candidates,
        SameDeviceGpuAdmission? admission, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        ct.ThrowIfCancellationRequested();
        if (candidates.Count == 0)
            throw new ArgumentException("At least one benchmark slot candidate is required.", nameof(candidates));

        if (admission != null && (admission.MaximumSlots < 2 || admission.ReservedBytes == 0 ||
            candidates.Count != 1 || candidates[0].DeviceCount != 1))
            throw new ArgumentException("Same-device admission requires a qualified single-device slot.", nameof(admission));

        lock (_sync)
        {
            if (_waiters.Count == 0 && TryReserveFirstAvailable(candidates, admission, out var immediate))
            {
                TraceQueue("dispatch", immediate!);
                return ValueTask.FromResult(immediate);
            }

            var waiter = new Waiter(candidates, admission);
            waiter.Node = _waiters.AddLast(waiter);
            TraceQueue("ready");

            if (ct.CanBeCanceled)
            {
                waiter.Cancellation = ct.Register(
                    static state =>
                    {
                        var pair = ((GpuResourceScheduler Scheduler, Waiter Waiter))state!;
                        pair.Scheduler.Cancel(pair.Waiter);
                    },
                    (this, waiter));
                if (waiter.Node == null)
                    waiter.Cancellation.Unregister();
            }

            return new ValueTask<GpuResourceLease>(waiter.Completion.Task);
        }
    }

    private void Cancel(Waiter waiter)
    {
        lock (_sync)
        {
            if (waiter.Node?.List == null)
                return;

            _waiters.Remove(waiter.Node);
            waiter.Node = null;
            waiter.Cancellation.Unregister();
            waiter.Completion.TrySetCanceled();
            TraceQueue("cancel");
            DispatchReady();
        }
    }

    private bool TryReserveFirstAvailable(IReadOnlyList<BenchmarkSlot> candidates,
        SameDeviceGpuAdmission? admission, [NotNullWhen(true)] out GpuResourceLease? selected)
    {
        foreach (var slot in candidates)
        {
            var keys = ReservationKeys(slot).ToArray();
            bool free = keys.All(key => !_devices.ContainsKey(key));
            if (!free && (admission == null || !CanShare(_devices[keys[0]], admission)))
                continue;

            if (admission is { ReservedHostBytes: > 0 } && _hostReservations.Count > 0 &&
                !HasHostCapacity(_hostReservations, admission))
                continue;

            SameDeviceGpuAdmission? reservation = admission;
            // An evaluator can still run exclusively when isolated fit has no live evidence.
            // Keep its host demand visible to other devices even in this case.
            if (free && admission != null &&
                (admission.ReadAvailableBytes() is not ulong live || live < admission.ReservedBytes ||
                 !HasHostCapacity(_hostReservations, admission)))
                reservation = null;
            if (admission is { ReservedHostBytes: > 0 })
                _hostReservations.Add(admission);

            foreach (int key in keys)
            {
                if (!_devices.TryGetValue(key, out var occupants))
                    _devices[key] = occupants = [];
                occupants.Add(reservation);
            }
            if (slot.UsesGpu)
                _activeGpuLeases++;
            else
                _activeCpuLeases++;
            selected = new GpuResourceLease(this, slot, reservation, admission);
            return true;
        }
        selected = null;
        return false;
    }

    private static bool CanShare(List<SameDeviceGpuAdmission?> occupants, SameDeviceGpuAdmission request)
    {
        if (occupants.Count >= request.MaximumSlots ||
            occupants.Any(item => item == null || item.Cohort != request.Cohort || occupants.Count >= item.MaximumSlots) ||
            request.ReadAvailableBytes() is not ulong free || request.ReservedBytes > free)
            return false;

        if (!HasHostCapacity(occupants, request))
            return false;

        // The live sample may already charge part of an active process'
        // footprint. Conservatively keep each unresolved full reservation.
        ulong remaining = free - request.ReservedBytes;
        foreach (var occupant in occupants)
        {
            if (occupant!.ReservedBytes > remaining)
                return false;
            remaining -= occupant.ReservedBytes;
        }
        return true;
    }

    private static bool HasHostCapacity(IEnumerable<SameDeviceGpuAdmission?> occupants, SameDeviceGpuAdmission request)
    {
        bool requiresHostEvidence = request.ReservedHostBytes > 0 ||
            occupants.Any(occupant => occupant is { ReservedHostBytes: > 0 });
        if (!requiresHostEvidence)
            return true;
        if (request.ReservedHostBytes == 0 || request.ReadAvailableHostBytes?.Invoke() is not ulong available ||
            request.ReservedHostBytes > available)
            return false;

        ulong remaining = available - request.ReservedHostBytes;
        foreach (var occupant in occupants)
        {
            if (occupant is not { ReservedHostBytes: > 0 } || occupant.ReservedHostBytes > remaining)
                return false;
            remaining -= occupant.ReservedHostBytes;
        }
        return true;
    }

    private void Release(GpuResourceLease lease, SameDeviceGpuAdmission? reservation, SameDeviceGpuAdmission? admission)
    {
        lock (_sync)
        {
            BenchmarkSlot slot = lease.Slot;
            if (admission is { ReservedHostBytes: > 0 })
                _hostReservations.Remove(admission);
            foreach (int device in ReservationKeys(slot))
                if (_devices[device].Remove(reservation) && _devices[device].Count == 0)
                    _devices.Remove(device);

            if (slot.UsesGpu)
                _activeGpuLeases--;
            else
                _activeCpuLeases--;
            TraceQueue("finish", lease);
            DispatchReady();
        }
    }

    private void DispatchReady()
    {
        while (_waiters.First is { Value: var waiter } &&
            TryReserveFirstAvailable(waiter.Candidates, waiter.Admission, out var lease))
        {
            _waiters.RemoveFirst();
            waiter.Node = null;
            // A cancellation callback can already be waiting on _sync.
            waiter.Cancellation.Unregister();
            TraceQueue("dispatch", lease!);
            waiter.Completion.TrySetResult(lease);
        }
    }

    private void TraceQueue(string action, GpuResourceLease? lease = null)
    {
        if (MagicQuant.Runtime.PipelineTrace.Enabled)
            MagicQuant.Runtime.PipelineTrace.Event("gpu.scheduler", new
            {
                action, readyDepth = _waiters.Count, reservedDevices = _devices.Count,
                activeReservations = _devices.Values.Sum(occupants => occupants.Count),
                activeGpuLeases = _activeGpuLeases, activeCpuLeases = _activeCpuLeases,
                devices = lease?.Slot.DeviceIndices, usesGpu = lease?.Slot.UsesGpu,
                leaseId = lease?.TraceId, profile = lease?.Slot.ProfileName,
                requestedVramBytes = lease?.RequestedVramBytes,
            });
    }

    private static IEnumerable<int> ReservationKeys(BenchmarkSlot slot) =>
        slot.DeviceIndices.Length == 0 ? [-1] : slot.DeviceIndices;

    private sealed class Waiter
    {
        public IReadOnlyList<BenchmarkSlot> Candidates { get; }
        public SameDeviceGpuAdmission? Admission { get; }
        public TaskCompletionSource<GpuResourceLease> Completion { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        public LinkedListNode<Waiter>? Node { get; set; }
        public CancellationTokenRegistration Cancellation { get; set; }

        public Waiter(IReadOnlyList<BenchmarkSlot> candidates, SameDeviceGpuAdmission? admission)
        {
            Candidates = candidates;
            Admission = admission;
        }
    }

    internal sealed class GpuResourceLease : IAsyncDisposable
    {
        private GpuResourceScheduler? _owner;
        public BenchmarkSlot Slot { get; }
        internal string TraceId { get; } = Guid.NewGuid().ToString("N");
        internal ulong? RequestedVramBytes => _admission?.ReservedBytes;
        private readonly SameDeviceGpuAdmission? _reservation;
        private readonly SameDeviceGpuAdmission? _admission;

        internal GpuResourceLease(GpuResourceScheduler owner, BenchmarkSlot slot, SameDeviceGpuAdmission? reservation,
            SameDeviceGpuAdmission? admission)
        {
            _owner = owner;
            Slot = slot;
            _reservation = reservation;
            _admission = admission;
        }

        public ValueTask DisposeAsync()
        {
            Interlocked.Exchange(ref _owner, null)?.Release(this, _reservation, _admission);
            return ValueTask.CompletedTask;
        }
    }
}
