using MagicQuant.Models;
using MagicQuant.Configuration;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models.DbModels;
using Microsoft.EntityFrameworkCore;
using Xunit;

namespace MagicQuant.Tests;

public class ImatrixIdentityServiceTests
{
    [Fact]
    public void Exact_extra_calibration_targets_have_deterministic_arguments_and_required_output_coverage()
    {
        var config = new RuntimeImatrixExecutionConfig
        {
            ExtraTensorNames = ["output_hc_up.weight", "output_hc_down.weight"],
        };
        var options = ImatrixService.GetExecutionOptions(config, null, ImatrixSourceKind.LocalDatasetFile);
        Assert.Equal(["--collect-tensors", "output_hc_down.weight,output_hc_up.weight"], options.Arguments);
        var incomplete = new GgufTensorReadResult { TensorNames = ["output_hc_down.weight.in_sum2"] };
        Assert.Throws<InvalidDataException>(() =>
            ImatrixService.ValidateExtraTensorCoverage(incomplete, ["output_hc_down.weight"]));
        incomplete.TensorNames.Add("output_hc_down.weight.counts");
        ImatrixService.ValidateExtraTensorCoverage(incomplete, ["output_hc_down.weight"]);
        config.ExtraTensorNames = ["output_hc_down.weight", "other,invalid.weight"];
        Assert.Throws<InvalidOperationException>(() =>
            ImatrixService.GetExecutionOptions(config, null, ImatrixSourceKind.LocalDatasetFile));
    }

    [Fact]
    public void CheckpointAndExecutionSettingsAreIndependentAndValidated()
    {
        ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig());
        Assert.Empty(ImatrixService.GetExecutionOptions(null, null, ImatrixSourceKind.LocalDatasetFile).Arguments);
        var checkpointOnly = new RuntimeImatrixConfig
        {
            Checkpoint = new RuntimeImatrixCheckpointConfig { IntervalChunks = 64, Resume = false }
        };
        if (OperatingSystem.IsLinux())
        {
            Assert.Empty(ImatrixService.GetExecutionOptions(null, checkpointOnly.Checkpoint, ImatrixSourceKind.LocalDatasetFile).Arguments);
            var resume = new RuntimeImatrixCheckpointConfig { IntervalChunks = 64 };
            var resumable = ImatrixService.GetExecutionOptions(new RuntimeImatrixExecutionConfig { GpuLayers = 0 }, resume,
                ImatrixSourceKind.LocalDatasetFile);
            Assert.Equal(["--n-gpu-layers", "0", "--fit", "off"], resumable.Arguments);
            Assert.Throws<InvalidOperationException>(() => ImatrixService.GetExecutionOptions(
                null, resume, ImatrixSourceKind.LocalDatasetFile));
            Assert.Throws<InvalidOperationException>(() => ImatrixService.GetExecutionOptions(
                new RuntimeImatrixExecutionConfig { GpuLayers = 0, Fit = "on" }, resume, ImatrixSourceKind.LocalDatasetFile));
        }
        else Assert.Throws<PlatformNotSupportedException>(() => ImatrixService.ValidateExecutionConfiguration(checkpointOnly));

        var execution = ImatrixService.GetExecutionOptions(new RuntimeImatrixExecutionConfig
        {
            Profile = "memory_constrained", LoadMode = "mmap", BatchSize = 64, ContextSize = 512,
            Threads = 4, Devices = ["ROCm0"], Fit = "off"
        }, null, ImatrixSourceKind.LocalDatasetFile);
        Assert.Equal(["--ctx-size", "512", "--threads", "4", "--batch-size", "64", "--device", "ROCm0", "--load-mode", "mmap", "--no-host", "--fit", "off"],
            execution.Arguments);

        Assert.Throws<InvalidOperationException>(() => ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig
        {
            Checkpoint = new RuntimeImatrixCheckpointConfig { IntervalChunks = 0 }
        }));
        Assert.Throws<InvalidOperationException>(() => ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig
        {
            ImatrixUrl = "https://example.com/imatrix.gguf",
            Checkpoint = new RuntimeImatrixCheckpointConfig { IntervalChunks = 64 }
        }));
        Assert.Throws<InvalidOperationException>(() => ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig
        {
            Execution = new RuntimeImatrixExecutionConfig { BatchSize = 64, MicroBatchSize = 128 }
        }));
        Assert.Throws<InvalidOperationException>(() => ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig
        {
            Execution = new RuntimeImatrixExecutionConfig { ContextSize = 64, BatchSize = 96 }
        }));
        Assert.Throws<InvalidOperationException>(() => ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig
        {
            Execution = new RuntimeImatrixExecutionConfig { Devices = ["none", "ROCm0"] }
        }));
        Assert.Throws<InvalidOperationException>(() => ImatrixService.ValidateExecutionConfiguration(new RuntimeImatrixConfig
        {
            Execution = new RuntimeImatrixExecutionConfig { Fit = "automatic" }
        }));
    }

    [Fact]
    public void SelectsLatestCompleteCheckpointAndRejectsForeignIdentityOrCoverage()
    {
        var directory = Directory.CreateTempSubdirectory("mq-imatrix-checkpoint-");
        try
        {
            string output = Path.Combine(directory.FullName, "worker.gguf");
            foreach (string suffix in new[] { ".at_9", ".at_10", ".at_12.partial", ".at_13.tmp", ".at_0" })
                File.WriteAllText(output + suffix, "fixture");

            Assert.Equal((output + ".at_10", 10), ImatrixService.FindLatestCheckpoint(output));
            var metadata = new GgufTensorReadResult
            {
                ImatrixCheckpointIdentity = new string('a', 64),
                ImatrixChunkCount = 10,
                ImatrixChunkSize = 512
            };
            ImatrixService.ValidateCheckpointCoverage(metadata, new string('a', 64), 10);
            Assert.Throws<InvalidDataException>(() => ImatrixService.ValidateCheckpointCoverage(metadata, new string('b', 64), 10));
            Assert.Throws<InvalidDataException>(() => ImatrixService.ValidateCheckpointCoverage(metadata, new string('a', 64), 11));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public void LocalImatrixMetadataRequiresTheSameDatasetContent()
    {
        string path = Path.GetFullPath("calibration.jsonl");
        string originalHash = new('a', 64);
        string updatedHash = new('b', 64);
        var request = new ImatrixRequest { LocalDatasetFile = path, DatasetSplit = "text" };
        var metadata = new ImatrixMetadataSidecar
        {
            SourceKind = "local_dataset_file",
            LocalDatasetFile = path,
            DatasetSplit = "text",
            LocalDatasetSha256 = originalHash
        };
        var legacyMetadata = new ImatrixMetadataSidecar
        {
            SourceKind = metadata.SourceKind,
            LocalDatasetFile = path,
            DatasetSplit = "text"
        };

        Assert.True(ImatrixService.MetadataMatchesRequest(metadata, request, ImatrixSourceKind.LocalDatasetFile, originalHash));
        Assert.False(ImatrixService.MetadataMatchesRequest(metadata, request, ImatrixSourceKind.LocalDatasetFile, updatedHash));
        Assert.False(ImatrixService.MetadataMatchesRequest(legacyMetadata, request, ImatrixSourceKind.LocalDatasetFile, originalHash));
    }

    [Fact]
    public async Task EnsureActiveImatrixIdentityHash_IsStableForSameArtifact()
    {
        string temp = Path.GetTempFileName();
        await File.WriteAllTextAsync(temp, "imatrix-test-content");

        Cache.IsImatrixAvailable = true;
        Cache.ActiveImatrixPath = temp;
        Cache.ActiveImatrixIdentityHash = null;

        var first = await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync();
        Cache.ActiveImatrixIdentityHash = null;
        var second = await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync();

        Assert.False(string.IsNullOrWhiteSpace(first));
        Assert.Equal(first, second);

        File.Delete(temp);
    }

    [Fact]
    public async Task ResolveCurrentImatrixDefinitionId_SameModelSameImatrix_ReusesSameRow()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), "mq-imatrix-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);

        Cache.MagicQuantDirectory = tempRoot;
        Cache.CurrentModelId = "model-test-same";

        string tempImatrix = Path.Combine(tempRoot, "imatrix.dat");
        await File.WriteAllTextAsync(tempImatrix, "same-imatrix");

        Cache.IsImatrixAvailable = true;
        Cache.ActiveImatrixPath = tempImatrix;
        Cache.ActiveImatrixIdentityHash = null;

        await using var db = new MagicQuantContext();
        var model = await db.AiModelHashes.FirstOrDefaultAsync(x => x.UniqueHash == Cache.CurrentModelId);
        if (model == null)
        {
            model = new AiModelHash { UniqueHash = Cache.CurrentModelId };
            db.AiModelHashes.Add(model);
            await db.SaveChangesAsync();
        }

        var first = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, model.Id, createIfMissing: true);
        var second = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, model.Id, createIfMissing: true);

        Assert.NotNull(first);
        Assert.Equal(first, second);
    }

    [Fact]
    public async Task ResolveCurrentImatrixDefinitionId_NoImatrix_ReturnsNull()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), "mq-imatrix-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);

        Cache.MagicQuantDirectory = tempRoot;
        Cache.CurrentModelId = "model-test-none";
        Cache.IsImatrixAvailable = false;
        Cache.ActiveImatrixPath = null;
        Cache.ActiveImatrixIdentityHash = null;

        await using var db = new MagicQuantContext();
        var model = await db.AiModelHashes.FirstOrDefaultAsync(x => x.UniqueHash == Cache.CurrentModelId);
        if (model == null)
        {
            model = new AiModelHash { UniqueHash = Cache.CurrentModelId };
            db.AiModelHashes.Add(model);
            await db.SaveChangesAsync();
        }

        var id = await ImatrixIdentityService.ResolveCurrentImatrixDefinitionIdAsync(db, model.Id, createIfMissing: false);
        Assert.Null(id);
    }
}
