using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class EncodingDemandReservationsTests
{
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
