using MagicQuant.Services;
using MQ.DB;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ScratchStorageServiceTests
{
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
            var storage = new ScratchStorageService();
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
            var storage = new ScratchStorageService();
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
