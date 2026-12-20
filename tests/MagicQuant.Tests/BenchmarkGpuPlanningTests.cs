using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public class BenchmarkGpuPlanningTests
{
    private const ulong Q8Size = 29_047_084_736UL;

    [Fact]
    public void Component_capacity_probe_uses_measured_depth_without_a_configured_cap()
    {
        Assert.Equal(12, BenchmarkService.ResolveMeasuredComponentOffloadLimit(12, 19, null));
        string[] lazyLog = ["add: tensor per_layer_token_embd.weight (size = 20480 MiB) lazy read enabled"];
        Assert.True(BenchmarkService.ConfirmsLazyComponentPlacement(lazyLog, ["per_layer_token_embd.weight"]));
        Assert.False(BenchmarkService.ConfirmsLazyComponentPlacement(lazyLog, ["per_layer_token_embd.weight", "another.weight"]));
        Assert.False(BenchmarkService.ConfirmsLazyComponentPlacement([], ["per_layer_token_embd.weight"]));
    }

    [Fact]
    public void Carrier_checkpoint_round_trips_gpu_slot_with_measured_samples()
    {
        var slot = new BenchmarkSlot(0, "shared", [1], 18, [new(18, true, 7.59, 21.70)]);
        string json = System.Text.Json.JsonSerializer.Serialize(slot);
        var restored = Assert.IsType<BenchmarkSlot>(
            System.Text.Json.JsonSerializer.Deserialize<BenchmarkSlot>(json));

        Assert.Equal(slot.ProfileName, restored.ProfileName);
        Assert.Equal(slot.DeviceIndices, restored.DeviceIndices);
        Assert.Equal(slot.Q8StableNgl, restored.Q8StableNgl);
        Assert.Equal(slot.ProbeSamples, restored.ProbeSamples);
    }

    [Fact]
    public void Component_offload_stays_within_both_measured_anchors_and_explicit_cap()
    {
        Assert.Equal(4, BenchmarkService.ResolveMeasuredComponentOffloadLimit(6, 11, 4));
        Assert.Equal(6, BenchmarkService.ResolveMeasuredComponentOffloadLimit(6, 11, 12));
        Assert.Equal(5, BenchmarkService.ResolveMeasuredComponentOffloadLimit(8, 5, 12));
        Assert.Throws<InvalidOperationException>(() => BenchmarkService.ResolveMeasuredComponentOffloadLimit(0, 11, 4));
    }

    [Fact]
    public void Measurement_topology_ignores_timings_and_preserves_numerical_routing()
    {
        var first = new BenchmarkTopologyProfile("shared",
            [new BenchmarkSlot(0, "shared", [0, 1], 20, [new(20, true, 1, 2)])], 1, 1);
        var slot = first.Slots[0];
        string Fingerprint(BenchmarkTopologyProfile profile) =>
            BenchmarkEvidenceService.HashJson(BenchmarkMeasurementTopology.Describe(profile));

        Assert.Equal(Fingerprint(first), Fingerprint(first with
        {
            MeasuredJobsPerSecond = 9,
            MeasuredSecondsPerPass = 8,
            Slots = [slot with { ProbeSamples = [new(20, true, 9, 10)] }]
        }));
        Assert.NotEqual(Fingerprint(first), Fingerprint(first with { Slots = [slot with { Q8StableNgl = 19 }] }));
        Assert.NotEqual(Fingerprint(first), Fingerprint(first with { Slots = [slot with { DeviceIndices = [1, 0] }] }));
        Assert.NotEqual(Fingerprint(first), Fingerprint(first with { Slots = [slot with { SlotId = 1 }] }));
    }

    [Theory]
    [InlineData(29_047_084_736UL, 44)]
    [InlineData(21_998_012_096UL, 58)]
    [InlineData(17_624_999_616UL, 66)]
    public void ResolveNglForModel_ScalesAndClampsAtFullOffload(ulong size, int expected)
    {
        int result = BenchmarkGpuPlanner.ResolveNglForModel(Q8Size, 44, 66, size);
        Assert.Equal(expected, result);
    }

    [Fact]
    public void EstimateIndependentCrossover_UsesMeasuredPerSlotScaling()
    {
        var slots = new[]
        {
            Slot(0, 44, (35, 6.59), (41, 5.83), (44, 5.45)),
            Slot(1, 57, (48, 4.38), (56, 3.28), (57, 3.17))
        };

        ulong crossover = BenchmarkGpuPlanner.EstimateIndependentCrossoverBytes(
            Q8Size,
            maxOffloadNgl: 66,
            sharedSecondsPerPass: 1.60,
            slots);

        double gib = crossover / 1024d / 1024d / 1024d;
        Assert.InRange(gib, 22d, 27d);
    }

    [Theory]
    [InlineData(true, 20_000_000_000UL, true)]
    [InlineData(false, 20_000_000_000UL, false)]
    [InlineData(true, 26_000_000_000UL, false)]
    public void ShouldUseIndependentTopology_RequiresConcurrentBatchIntent(
        bool allowIndependentTopology,
        ulong modelSizeBytes,
        bool expected)
    {
        bool result = BenchmarkGpuPlanner.ShouldUseIndependentTopology(
            modelSizeBytes,
            independentMaxModelSizeBytes: 25_000_000_000UL,
            independentSlotCount: 2,
            allowIndependentTopology);

        Assert.Equal(expected, result);
    }

    [Fact]
    public void RankIndependentSlots_NearFullCandidateUsesWeakerDevice()
    {
        var slots = new[]
        {
            Slot(0, 44, (35, 6.5), (44, 5.4)),
            Slot(1, 57, (48, 4.3), (57, 3.1))
        };

        var ranked = BenchmarkGpuPlanner.RankIndependentSlotsForModel(
            slots,
            Q8Size,
            maxOffloadNgl: 66,
            modelSizeBytes: 19_500_000_000UL);

        Assert.Equal(0, ranked[0].DeviceIndices[0]);
        Assert.Equal(65, BenchmarkGpuPlanner.ResolveNglForModel(Q8Size, 44, 66, 19_500_000_000UL));
    }

    [Fact]
    public void RankIndependentSlots_LargeCandidateUsesStrongerDevice()
    {
        var slots = new[]
        {
            Slot(0, 44, (35, 6.5), (44, 5.4)),
            Slot(1, 57, (48, 4.3), (57, 3.1))
        };

        var ranked = BenchmarkGpuPlanner.RankIndependentSlotsForModel(
            slots,
            Q8Size,
            maxOffloadNgl: 66,
            modelSizeBytes: 22_900_000_000UL);

        Assert.Equal(1, ranked[0].DeviceIndices[0]);
        Assert.True(
            BenchmarkGpuPlanner.ResolveNglForModel(Q8Size, 44, 66, 22_900_000_000UL) <
            BenchmarkGpuPlanner.ResolveNglForModel(Q8Size, 57, 66, 22_900_000_000UL));
    }

    [Fact]
    public async Task ResourceScheduler_UsesCandidateSpecificSlotRanking()
    {
        var scheduler = new GpuResourceScheduler();
        var slots = new[]
        {
            Slot(0, 44, (35, 6.5), (44, 5.4)),
            Slot(1, 57, (48, 4.3), (57, 3.1))
        };
        var smaller = BenchmarkGpuPlanner.RankIndependentSlotsForModel(
            slots, Q8Size, 66, 19_500_000_000UL);
        var larger = BenchmarkGpuPlanner.RankIndependentSlotsForModel(
            slots, Q8Size, 66, 22_900_000_000UL);

        await using var first = await scheduler.AcquireAsync(smaller);
        await using var second = await scheduler.AcquireAsync(larger);

        Assert.Equal(0, first.Slot.DeviceIndices[0]);
        Assert.Equal(1, second.Slot.DeviceIndices[0]);
    }

    [Fact]
    public async Task ResourceScheduler_ReservesDisjointSingleGpuSlotsConcurrently()
    {
        var scheduler = new GpuResourceScheduler();
        var slots = new[] { Slot(0, 44, (35, 6.5), (44, 5.4)), Slot(1, 57, (48, 4.3), (57, 3.1)) };

        await using var first = await scheduler.AcquireAsync(slots);
        await using var second = await scheduler.AcquireAsync(slots);

        Assert.NotEqual(first.Slot.DeviceIndices[0], second.Slot.DeviceIndices[0]);
    }

    [Fact]
    public async Task ResourceScheduler_SharedSlotWaitsUntilAllDevicesAreFree()
    {
        var scheduler = new GpuResourceScheduler();
        var singleSlots = new[] { Slot(0, 44, (35, 6.5), (44, 5.4)), Slot(1, 57, (48, 4.3), (57, 3.1)) };
        var sharedSlots = new[] { new BenchmarkSlot(2, "shared", [0, 1], 66, []) };

        var first = await scheduler.AcquireAsync(singleSlots);
        var sharedTask = scheduler.AcquireAsync(sharedSlots).AsTask();

        Assert.False(sharedTask.IsCompleted);
        await first.DisposeAsync();

        await using var shared = await sharedTask.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal([0, 1], shared.Slot.DeviceIndices);
    }

    [Fact]
    public async Task ResourceScheduler_CancelledHeadDispatchesReadyIndependentSlot()
    {
        var scheduler = new GpuResourceScheduler();
        var first = Slot(0, 44, (35, 6.5), (44, 5.4));
        var second = Slot(1, 57, (48, 4.3), (57, 3.1));
        await using var occupied = await scheduler.AcquireAsync([first]);
        using var cancellation = new CancellationTokenSource();
        var cancelled = scheduler.AcquireAsync([first], cancellation.Token).AsTask();
        var available = scheduler.AcquireAsync([second]).AsTask();

        Assert.False(available.IsCompleted);
        cancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled);
        await using var lease = await available.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal(1, lease.Slot.DeviceIndices[0]);
    }

    [Fact]
    public async Task ResourceScheduler_SharedSlotsRespectLiveFitAndExcludeOrdinaryWork()
    {
        var scheduler = new GpuResourceScheduler();
        var slot = Slot(1, 57, (48, 4.3), (57, 3.1));
        ulong? available = 100;
        var shared = new SameDeviceGpuAdmission("qualified", 2, 40, () => available);
        await using var first = await scheduler.AcquireAsync([slot], admission: shared);
        available = 60;
        var secondTask = scheduler.AcquireAsync([slot], admission: shared).AsTask();
        Assert.False(secondTask.IsCompleted);
        available = 100;
        await first.DisposeAsync();
        await using var second = await secondTask.WaitAsync(TimeSpan.FromSeconds(2));
        await using var third = await scheduler.AcquireAsync([slot], admission: shared);
        var exclusiveTask = scheduler.AcquireAsync([slot]).AsTask();
        Assert.False(exclusiveTask.IsCompleted);
        await second.DisposeAsync();
        Assert.False(exclusiveTask.IsCompleted);
        await third.DisposeAsync();
        await using var exclusive = await exclusiveTask.WaitAsync(TimeSpan.FromSeconds(2));
    }

    [Fact]
    public async Task ResourceScheduler_MissingPhysicalEvidenceKeepsTheExclusiveRoute()
    {
        var scheduler = new GpuResourceScheduler();
        var slot = Slot(1, 57, (48, 4.3), (57, 3.1));
        ulong? available = null;
        var shared = new SameDeviceGpuAdmission("qualified", 2, 40, () => available);
        await using var first = await scheduler.AcquireAsync([slot], admission: shared);
        available = 100;
        var nextTask = scheduler.AcquireAsync([slot], admission: shared).AsTask();
        Assert.False(nextTask.IsCompleted);
        await first.DisposeAsync();
        await using var second = await nextTask.WaitAsync(TimeSpan.FromSeconds(2));
    }

    [Fact]
    public void ConcurrencyReceipt_BindsClassDeviceOffloadAndModelSize()
    {
        var receipt = new SelectedGpuConcurrencyReceipt(1, new string('a', 64),
            "GPU-0123456789abcdef", "ffff:ff:1f.7", 25, 3, 100, 150, 20);
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, System.Text.Json.JsonSerializer.Serialize(receipt));
            SameDeviceGpuAdmission? Resolve(string? cohort = null, string? uuid = null, int ngl = 25, ulong length = 100) =>
                SelectedGpuConcurrencyReceipt.TryCreateAdmission(path, cohort ?? receipt.ClassSha256,
                    uuid ?? receipt.RocmDeviceUuid, ngl, length);

            Assert.Null(Resolve(cohort: new string('b', 64)));
            Assert.Null(Resolve(uuid: "GPU-other-device"));
            Assert.Null(Resolve(ngl: 24));
            Assert.Null(Resolve(length: 101));
            if (OperatingSystem.IsLinux())
            {
                var admission = Assert.IsType<SameDeviceGpuAdmission>(Resolve());
                Assert.Equal(3, admission.MaximumSlots);
                Assert.Null(admission.ReadAvailableBytes());
            }

            File.WriteAllText(path, "{");
            Assert.Null(Resolve());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void TopologyCacheCodec_RoundTripsMeasuredProfiles()
    {
        var independentSlots = new[]
        {
            Slot(0, 44, (35, 6.59), (44, 5.45)),
            Slot(1, 57, (48, 4.38), (57, 3.17))
        };
        var shared = new BenchmarkTopologyProfile(
            "shared", [new BenchmarkSlot(2, "shared", [0, 1], 66, [])], 0.1, 1.6);
        var independent = new BenchmarkTopologyProfile("independent", independentSlots, 0.08, 0);

        string json = BenchmarkTopologyCacheCodec.Serialize(66, 26_000_000_000UL, shared, independent);
        bool ok = BenchmarkTopologyCacheCodec.TryDeserialize(
            json, out int maxNgl, out ulong crossover, out var loadedShared, out var loadedIndependent);

        Assert.True(ok);
        Assert.Equal(66, maxNgl);
        Assert.Equal(26_000_000_000UL, crossover);
        Assert.Equal([0, 1], loadedShared!.Slots.Single().DeviceIndices);
        Assert.Equal([44, 57], loadedIndependent!.Slots.Select(x => x.Q8StableNgl).ToArray());
    }

    [Fact]
    public void Host_budget_uses_reclaimable_availability_and_keeps_system_headroom()
    {
        string[] sample = ["MemTotal: 10000 kB", "MemFree: 100 kB", "MemAvailable: 4000 kB"];
        Assert.Equal(3000UL * 1024, HostEvaluatorBudget.AvailableBytes(sample, 90));
        Assert.Equal(0UL, HostEvaluatorBudget.AvailableBytes(sample, 50));
        Assert.Null(HostEvaluatorBudget.AvailableBytes(sample.Take(2), 90));
        Assert.Null(HostEvaluatorBudget.AvailableBytes(sample, 100));
    }

    [Fact]
    public void Host_prefetch_respects_live_headroom_and_the_configured_limit()
    {
        Assert.Equal(20, HostEvaluatorBudget.LimitPrefetchBytes(20, 60, 100));
        Assert.Equal(10, HostEvaluatorBudget.LimitPrefetchBytes(20, 60, 70));
        Assert.Equal(0, HostEvaluatorBudget.LimitPrefetchBytes(20, 60, 60));
        Assert.Equal(0, HostEvaluatorBudget.LimitPrefetchBytes(20, 60, 59));
        Assert.Equal(0, HostEvaluatorBudget.LimitPrefetchBytes(20, 60, null));
        Assert.Equal(0, HostEvaluatorBudget.LimitPrefetchBytes(0, 60, 100));
    }

    [Fact]
    public async Task Concurrent_admission_rechecks_host_fit_after_active_reservations()
    {
        var scheduler = new GpuResourceScheduler();
        var slot = Slot(1, 25);
        ulong? hostAvailable = 90;
        var admission = new SameDeviceGpuAdmission("host-fit", 3, 20, () => 100, 40, () => hostAvailable);
        await using var first = await scheduler.AcquireAsync([slot], admission: admission);
        hostAvailable = 75;
        var pending = scheduler.AcquireAsync([slot], admission: admission).AsTask();
        Assert.False(pending.IsCompleted);
        await first.DisposeAsync();
        await using var next = await pending.WaitAsync(TimeSpan.FromSeconds(2));
        hostAvailable = 100;
        await using var third = await scheduler.AcquireAsync([slot], admission: admission);
    }

    [Fact]
    public async Task Host_admission_covers_starting_work_across_devices_and_exclusive_fallback()
    {
        var scheduler = new GpuResourceScheduler();
        var firstDevice = new SameDeviceGpuAdmission("gpu-a", 3, 20, () => null, 40, () => 75);
        var secondDevice = new SameDeviceGpuAdmission("gpu-b", 3, 20, () => 100, 40, () => 75);
        await using var first = await scheduler.AcquireAsync([Slot(0, 25)], admission: firstDevice);

        var pending = scheduler.AcquireAsync([Slot(1, 25)], admission: secondDevice).AsTask();
        Assert.False(pending.IsCompleted);
        await first.DisposeAsync();
        await using var next = await pending.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal([1], next.Slot.DeviceIndices);
    }

    private static BenchmarkSlot Slot(
        int device,
        int stableNgl,
        params (int Ngl, double Seconds)[] samples)
        => new(
            SlotId: device,
            ProfileName: "independent",
            DeviceIndices: [device],
            Q8StableNgl: stableNgl,
            ProbeSamples: samples
                .Select(x => new GpuProbeSample(x.Ngl, true, x.Seconds, x.Seconds * 3d))
                .ToArray());
}
