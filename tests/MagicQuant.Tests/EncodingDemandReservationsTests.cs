using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class EncodingDemandReservationsTests
{
    [Fact]
    public async Task Encoding_working_sets_share_only_when_live_headroom_covers_all_reservations()
    {
        ulong? available = 100;
        var budget = new EncodingWorkingSetBudget(() => available);
        using var first = await budget.AcquireAsync(40, default);
        using var second = await budget.AcquireAsync(35, default);
        var waiting = budget.AcquireAsync(30, default).AsTask();
        Assert.False(waiting.IsCompleted);

        available = null;
        second.Dispose();
        Assert.False(waiting.IsCompleted);
        first.Dispose();
        using var exclusive = await waiting.WaitAsync(TimeSpan.FromSeconds(2));
        using var cancelled = new CancellationTokenSource();
        var blocked = budget.AcquireAsync(1, cancelled.Token).AsTask();
        cancelled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => blocked);
    }

    [Fact]
    public async Task DisjointRequestsProceedAndOverlappingSetsWaitAtomically()
    {
        var queue = new EncodingDemandReservations();
        using var first = await queue.AcquireAsync(["a", "b"], default);
        var waiting = queue.AcquireAsync(["b", "c"], default);
        Assert.False(waiting.IsCompleted);
        using var disjoint = await queue.AcquireAsync(["c", "d"], default).WaitAsync(TimeSpan.FromSeconds(2));
        first.Dispose();
        Assert.False(waiting.IsCompleted);
        disjoint.Dispose();
        using var completed = await waiting.WaitAsync(TimeSpan.FromSeconds(2));
    }

    [Fact]
    public async Task CancellationLeavesTheSharedEncodingAndOtherKeysAvailable()
    {
        var queue = new EncodingDemandReservations();
        using var held = await queue.AcquireAsync(["a"], default);
        using var cancellation = new CancellationTokenSource();
        var waiting = queue.AcquireAsync(["a", "b"], cancellation.Token);
        cancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiting);
        using var other = await queue.AcquireAsync(["b"], default).WaitAsync(TimeSpan.FromSeconds(2));
        held.Dispose();
        using var next = await queue.AcquireAsync(["a"], default).WaitAsync(TimeSpan.FromSeconds(2));
    }
}
