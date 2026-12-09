using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ScratchCapacityReservationTests
{
    [Fact]
    public void AdmitsMultipleWritersAndHoldsPublishedBytesUntilCleanup()
    {
        var ledger = new ScratchCapacityReservations(Guid.NewGuid().ToString("N"));
        Assert.True(ledger.TryReserve(40, 100, "volume", () => 100, out var first));
        using var firstLease = first!;
        Assert.True(ledger.TryReserve(40, 100, "volume", () => 100, out var second));
        using var secondLease = second!;
        firstLease.Published();
        Assert.False(ledger.TryReserve(30, 100, "volume", () => 60, out _));
        firstLease.Dispose();
        Assert.True(ledger.TryReserve(60, 100, "volume", () => 100, out var next));
        next!.Dispose();
    }

    [Fact]
    public void PublishedBytesAreNotSubtractedAgainFromFilesystemFreeSpace()
    {
        var ledger = new ScratchCapacityReservations(Guid.NewGuid().ToString("N"));
        Assert.True(ledger.TryReserve(40, 100, "volume", () => 100, out var first));
        using var firstLease = first!;
        Assert.False(ledger.TryReserve(60, 100, "volume", () => 60, out _));
        firstLease.Published();
        Assert.True(ledger.TryReserve(60, 100, "volume", () => 60, out var second));
        second!.Dispose();
    }

    [Fact]
    public void PartitionsShareThePhysicalBudgetButNotFilesystemFreeBytes()
    {
        var ledger = new ScratchCapacityReservations(Guid.NewGuid().ToString("N"));
        Assert.True(ledger.TryReserve(45, 100, "left", () => 45, out var first));
        using var firstLease = first!;
        Assert.False(ledger.TryReserve(56, 100, "right", () => 100, out _));
        Assert.True(ledger.TryReserve(55, 100, "right", () => 55, out var second));
        second!.Dispose();
    }

    [Fact]
    public async Task BlocksFromAnInProgressWriteAreNotChargedTwice()
    {
        if (!OperatingSystem.IsLinux())
            return;
        string path = Path.GetTempFileName();
        try
        {
            const int reserve = 64 * 1024;
            using (var stream = File.OpenWrite(path))
            {
                await stream.WriteAsync(new byte[reserve]);
                stream.Flush(flushToDisk: true);
            }
            var ledger = new ScratchCapacityReservations(Guid.NewGuid().ToString("N"));
            Assert.True(ledger.TryReserve(reserve, 2 * reserve, "volume", () => reserve, out var first));
            using var firstLease = first!;
            firstLease.TrackArtifact(path);
            Assert.True(LinuxEvidenceFileStamp.AllocatedBytes(path) >= reserve);
            Assert.True(ledger.TryReserve(reserve, 2 * reserve, "volume", () => reserve, out var second));
            second!.Dispose();
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task ConcurrentAdmissionCannotOvercommitADevice()
    {
        var ledger = new ScratchCapacityReservations(Guid.NewGuid().ToString("N"));
        var results = await Task.WhenAll(Enumerable.Range(0, 20).Select(_ => Task.Run(() =>
        {
            ledger.TryReserve(30, 100, "volume", () => 100, out var result);
            return result;
        })));
        try { Assert.Equal(3, results.Count(result => result != null)); }
        finally
        {
            foreach (var result in results)
                result?.Dispose();
        }
    }
}
