using System.Diagnostics;
using MagicQuant.Runtime;
using MagicQuant.Services;
using MQ.DB;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ScratchStorageServiceTests
{
    [Fact]
    public async Task Shared_root_cleanup_protects_ordinary_leases_and_reclaims_abandoned_leases()
    {
        string temp = Directory.CreateTempSubdirectory("mq-shared-scratch-").FullName;
        var oldRoots = Cache.ScratchRoots;
        var oldRuntime = Cache.MagicQuantDirectory;
        try
        {
            Cache.ScratchRoots = [temp];
            Cache.MagicQuantDirectory = temp;
            var storage = new ScratchStorageService(null, _ => temp);
            await using var live = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample, "ordinary");
            await File.WriteAllTextAsync(live.GgufPath, "in use");
            string root = Path.Combine(temp, ".MagicQuant_tmp");

            var start = new ProcessStartInfo("dotnet");
            start.ArgumentList.Add(typeof(ProcessFixture.Program).Assembly.Location);
            start.ArgumentList.Add("wait");
            using var owner = Process.Start(start)!;
            try
            {
                async Task<string> MarkAsync(string parent, string marker)
                {
                    string directory = Path.Combine(parent, Guid.NewGuid().ToString("N"));
                    Directory.CreateDirectory(directory);
                    await File.WriteAllTextAsync(Path.Combine(directory, "lease.json"), marker);
                    return directory;
                }

                string legacy = await MarkAsync(root, $$"""{"process_id":{{owner.Id}},"overlap":false}""");
                string foreign = await MarkAsync(Path.GetDirectoryName(live.LeaseDirectory)!,
                    System.Text.Json.JsonSerializer.Serialize(new
                    {
                        process_id = owner.Id,
                        process_started_utc = owner.StartTime.ToUniversalTime(),
                        overlap = false
                    }));
                string reusedPid = await MarkAsync(root, $$"""{"process_id":{{owner.Id}},"process_started_utc":"2000-01-01T00:00:00Z"}""");
                string malformed = await MarkAsync(root, """{"process_id":"unknown"}""");
                string unpublished = Path.Combine(Path.GetDirectoryName(live.LeaseDirectory)!, Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(unpublished);

                string emptyNamespace = Path.Combine(root, "empty-model");
                Directory.CreateDirectory(emptyNamespace);
                var cleaner = new ScratchStorageService(null, _ => temp);
                await cleaner.CleanupStaleScratchArtifactsAsync();
                Assert.True(Directory.Exists(emptyNamespace));
                Assert.True(File.Exists(live.GgufPath));
                Assert.True(Directory.Exists(legacy));
                Assert.True(Directory.Exists(foreign));
                Assert.True(Directory.Exists(malformed));
                Assert.True(Directory.Exists(unpublished));
                Assert.False(Directory.Exists(reusedPid));

                owner.Kill();
                await owner.WaitForExitAsync();
                await cleaner.CleanupStaleScratchArtifactsAsync();
                Assert.False(Directory.Exists(legacy));
                Assert.False(Directory.Exists(foreign));
                Assert.True(File.Exists(live.GgufPath));
            }
            finally
            {
                if (!owner.HasExited)
                    owner.Kill();
                await owner.WaitForExitAsync();
            }
        }
        finally
        {
            Cache.ScratchRoots = oldRoots;
            Cache.MagicQuantDirectory = oldRuntime;
            Directory.Delete(temp, recursive: true);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task Native_failure_or_cancellation_releases_writer_and_residence(
        bool published, bool cancel)
    {
        string temp = Directory.CreateTempSubdirectory("mq-native-overlap-").FullName;
        var oldRoots = Cache.ScratchRoots;
        var oldRuntime = Cache.MagicQuantDirectory;
        try
        {
            Cache.ScratchRoots = [temp];
            Cache.MagicQuantDirectory = temp;
            var storage = new ScratchStorageService(null, _ => temp);
            var lease = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "failing", reservationBytes: 4096);
            await using (lease)
            {
                byte[] header = new byte[24];
                "GGUF"u8.CopyTo(header);
                await File.WriteAllBytesAsync(lease.GgufPath, published ? header : header[..4]);
                if (published)
                    await lease.PublishForEvaluationAsync(default);

                var start = new ProcessStartInfo("dotnet");
                start.ArgumentList.Add(typeof(ProcessFixture.Program).Assembly.Location);
                start.ArgumentList.Add(cancel ? "wait" : "fail");
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
                var native = new ProcessRunner().RunAsync(start, lease.PrimaryLogPath, (line, _) =>
                {
                    if (cancel && line.StartsWith("ready:", StringComparison.Ordinal))
                        timeout.Cancel();
                }, timeout.Token);
                if (cancel)
                    await Assert.ThrowsAnyAsync<OperationCanceledException>(() => native);
                else
                    Assert.Equal(7, (await native).ExitCode);

                Assert.True(File.Exists(lease.GgufPath));
                if (!published)
                    await Assert.ThrowsAsync<InvalidDataException>(() => lease.PublishForEvaluationAsync(default));
            }

            Assert.False(Directory.Exists(lease.LeaseDirectory));
            await lease.DisposeAsync();
            using var recovery = new CancellationTokenSource(TimeSpan.FromSeconds(10));
            await using var next = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "next", ct: recovery.Token, reservationBytes: 4096);
            byte[] nextHeader = new byte[24];
            "GGUF"u8.CopyTo(nextHeader);
            await File.WriteAllBytesAsync(next.GgufPath, nextHeader);
            await next.PublishForEvaluationAsync(recovery.Token);
            await using var other = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "other", ct: recovery.Token, reservationBytes: 4096);
        }
        finally
        {
            Cache.ScratchRoots = oldRoots;
            Cache.MagicQuantDirectory = oldRuntime;
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task Multiple_roots_keep_writer_leases_on_the_control_path()
    {
        string temp = Directory.CreateTempSubdirectory("mq-overlap-fallback-").FullName;
        var oldRoots = Cache.ScratchRoots;
        var oldRuntime = Cache.MagicQuantDirectory;
        try
        {
            Cache.ScratchRoots = [Path.Combine(temp, "a"), Path.Combine(temp, "b")];
            Cache.MagicQuantDirectory = temp;
            var storage = new ScratchStorageService(null, root => root);
            Assert.Equal(2, storage.WriterCapacity);
            await using var first = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "one", reservationBytes: 4096);
            await using var second = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "two", reservationBytes: 4096);
            Assert.NotEqual(first.ScratchRoot, second.ScratchRoot);
            await first.PublishForEvaluationAsync(default);
            using var cancellation = new CancellationTokenSource();
            var blocked = storage.AcquireAsync(ScratchArtifactKind.QuantizedSample, "three",
                ct: cancellation.Token, reservationBytes: 4096);
            Assert.False(blocked.IsCompleted);
            cancellation.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await blocked);
        }
        finally
        {
            Cache.ScratchRoots = oldRoots;
            Cache.MagicQuantDirectory = oldRuntime;
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task Publication_releases_writer_but_keeps_artifact_and_residence_budget()
    {
        string temp = Directory.CreateTempSubdirectory("mq-overlap-").FullName;
        var oldRoots = Cache.ScratchRoots;
        var oldRuntime = Cache.MagicQuantDirectory;
        try
        {
            Cache.ScratchRoots = [temp];
            Cache.MagicQuantDirectory = temp;
            var storage = new ScratchStorageService(null, _ => temp);
            await using var first = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "one", reservationBytes: 4096);
            byte[] gguf = new byte[24];
            "GGUF"u8.CopyTo(gguf);
            await File.WriteAllBytesAsync(first.GgufPath, gguf);
            await first.PublishForEvaluationAsync(default);
            await using var second = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "two", reservationBytes: 4096);
            await storage.CleanupStaleScratchArtifactsAsync();
            Assert.True(File.Exists(first.GgufPath));
            await File.WriteAllTextAsync(second.GgufPath, "invalid");
            await Assert.ThrowsAsync<InvalidDataException>(() => second.PublishForEvaluationAsync(default));
            using var cancellation = new CancellationTokenSource();
            var blocked = storage.AcquireAsync(ScratchArtifactKind.QuantizedSample, "three",
                ct: cancellation.Token, reservationBytes: 4096);
            Assert.False(blocked.IsCompleted);
            cancellation.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await blocked);
            await first.DisposeAsync();
            Assert.False(File.Exists(first.GgufPath));
            await second.DisposeAsync();
            await Assert.ThrowsAsync<IOException>(() => storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "oversized", reservationBytes: long.MaxValue));
            await using var recovered = await storage.AcquireAsync(ScratchArtifactKind.QuantizedSample,
                "recovered", reservationBytes: 4096);
        }
        finally
        {
            Cache.ScratchRoots = oldRoots;
            Cache.MagicQuantDirectory = oldRuntime;
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task Roots_on_the_same_linux_filesystem_share_a_writer_across_services()
    {
        if (!OperatingSystem.IsLinux())
            return;
        string temp = Directory.CreateTempSubdirectory("mq-physical-root-").FullName;
        var oldRoots = Cache.ScratchRoots;
        var oldRuntime = Cache.MagicQuantDirectory;
        try
        {
            string left = Path.Combine(temp, "left"), right = Path.Combine(temp, "right");
            Directory.CreateDirectory(left);
            Directory.CreateDirectory(right);
            Cache.ScratchRoots = [left, right];
            Cache.MagicQuantDirectory = temp;
            var first = new ScratchStorageService();
            Assert.Equal(1, first.WriterCapacity);
            Assert.Equal(2, first.ConfiguredScratchRoots.Count);
            Cache.ScratchRoots = [right];
            var second = new ScratchStorageService();

            await using (var held = await first.AcquireAsync(ScratchArtifactKind.QuantizedSample, "first"))
            {
                using var metadataDeadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                await using (var metadata = await second.AcquireAsync(ScratchArtifactKind.MetadataRead, "graph",
                    ct: metadataDeadline.Token))
                {
                    await second.CleanupStaleScratchArtifactsAsync(metadataDeadline.Token);
                    Assert.True(File.Exists(Path.Combine(metadata.LeaseDirectory, "lease.json")));
                }

                using var cancellation = new CancellationTokenSource();
                var waiting = second.AcquireAsync(ScratchArtifactKind.QuantizedSample, "second", ct: cancellation.Token);
                Assert.False(waiting.IsCompleted);
                cancellation.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiting);
            }

            await using var next = await second.AcquireAsync(ScratchArtifactKind.QuantizedSample, "next");
            Assert.Equal(right, next.ScratchRoot);
        }
        finally
        {
            Cache.ScratchRoots = oldRoots;
            Cache.MagicQuantDirectory = oldRuntime;
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public void Linux_device_claim_uses_kernel_exclusion_and_releases_on_dispose()
    {
        if (!OperatingSystem.IsLinux())
            return;

        string key = $"test:{Guid.NewGuid():N}";
        Assert.True(ScratchDeviceWriterLease.TryAcquire(key, out var owner));
        using (owner)
        {
            Assert.NotNull(owner);
            Assert.False(ScratchDeviceWriterLease.TryAcquire(key, out var conflict));
            Assert.Null(conflict);
            Assert.True(ScratchDeviceWriterLease.TryAcquire(key + ":second", out var independent));
            independent?.Dispose();
        }

        Assert.True(ScratchDeviceWriterLease.TryAcquire(key, out var successor));
        successor?.Dispose();
    }

    [Fact]
    public void Mount_resolution_uses_escaped_path_boundaries_and_deepest_match()
    {
        string[] mounts =
        [
            "20 1 0:2 / / rw - overlay overlay rw",
            @"21 20 8:1 / /mnt/lab\040disk rw - ext4 /dev/sda1 rw",
            @"22 21 8:2 / /mnt/lab\040disk/sub rw - ext4 /dev/sda2 rw",
        ];
        Assert.Equal("8:2", ScratchDeviceIdentity.ResolveMountDevice("/mnt/lab disk/sub/files", mounts));
        Assert.Equal("8:1", ScratchDeviceIdentity.ResolveMountDevice("/mnt/lab disk/subdirectory", mounts));
        Assert.Equal("0:2", ScratchDeviceIdentity.ResolveMountDevice("/mnt/lab disk-copy", mounts));
    }

    [Fact]
    public async Task EmptyScratchRoots_FallsBackToSingleWriterCapacity()
    {
        var temp = Path.Combine(Path.GetTempPath(), "mq-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);

        Cache.MagicQuantDirectory = temp;
        Cache.ModelDirectory = temp;
        Cache.ModelMagicQuantDirectory = Path.Combine(temp, "MagicQuant");
        Cache.CurrentModelId = "test-model";
        Cache.ScratchRoots = new List<string>();

        var paths = new ModelArtifactPathService();
        var service = new ScratchStorageService(paths);

        Assert.Equal(1, service.WriterCapacity);

        await service.CleanupStaleScratchArtifactsAsync();
    }

    [Fact]
    public async Task PreserveOutput_PreventsLeaseDeletion()
    {
        var temp = Path.Combine(Path.GetTempPath(), "mq-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);

        Cache.MagicQuantDirectory = temp;
        Cache.ModelDirectory = temp;
        Cache.ModelMagicQuantDirectory = Path.Combine(temp, "MagicQuant");
        Cache.CurrentModelId = "test-model";
        Cache.ScratchRoots = new List<string> { temp };

        var paths = new ModelArtifactPathService();
        var service = new ScratchStorageService(paths);

        var lease = await service.AcquireAsync(ScratchArtifactKind.Other, "artifact");
        await File.WriteAllTextAsync(lease.GgufPath, "x");
        lease.PreserveOutput();
        await lease.DisposeAsync();

        Assert.True(Directory.Exists(lease.LeaseDirectory));

        await service.CleanupStaleScratchArtifactsAsync();
    }
}
