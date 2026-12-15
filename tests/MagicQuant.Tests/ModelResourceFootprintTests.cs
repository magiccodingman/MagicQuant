using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ModelResourceFootprintTests
{
    [Fact]
    public void Virtual_footprint_is_bound_to_the_graph_recipe_instead_of_a_file_hash()
    {
        string hash = new('a', 64);
        var evidence = new MQ.DB.Models.BenchmarkEvidenceManifest
        {
            CompareLogits = true,
            SelectedGraph = new(hash, new string('b', 64), Guid.NewGuid(), 128),
        };
        evidence.IdentityHash = BenchmarkEvidenceService.ComputeIdentityHash(evidence);
        var result = new MQ.DB.Models.BenchmarkResult { Evidence = evidence, ModelSizeBytes = 128 };
        var table = new ProtectedTensor("BF16", "32", 64, hash);
        var recipe = new TensorRecipe(hash, "source", "directory", [new("table", "source", "BF16", "32", 64, hash)]);
        var footprint = ModelResourceFootprint.MeasureRecipe(new(128, 64), recipe,
            new Dictionary<string, ProtectedTensor> { ["table"] = table });
        var receipt = SourcePreservationResourceReceipt.FromMeasurement(result, footprint);

        Assert.Equal(2, receipt.SchemaVersion);
        Assert.Equal(hash, receipt.GraphRecipeSha256);
        Assert.Empty(receipt.ArtifactSha256);
        Assert.True(receipt.Matches(result));
        Assert.False((receipt with { GraphRecipeSha256 = new string('c', 64) }).Matches(result));
    }

    [Fact]
    public void Virtual_recipe_accounts_for_standalone_padding_and_exactly_preserved_component()
    {
        var table = new ProtectedTensor("BF16", "40", 80, new string('a', 64));
        var recipe = new TensorRecipe("recipe", "source", "directory",
            [new("table", "source", table.Scheme, table.Shape, table.ByteCount, table.Sha256),
             new("trunk", "pack", "Q8_0", "32", 34, new string('b', 64))]);
        var layout = new TensorRecipeLayout(224, 114);
        var excluded = new Dictionary<string, ProtectedTensor> { ["table"] = table };

        var footprint = ModelResourceFootprint.MeasureRecipe(layout, recipe, excluded);

        Assert.Equal(224, footprint.SerializedBytes);
        Assert.Equal(144, footprint.OptimizationBytes);
        Assert.Equal(34, footprint.NonComponentTensorPayloadBytes);
        Assert.Equal(110, footprint.SerializedOverheadBytes);
        excluded["table"] = table with { Sha256 = new string('c', 64) };
        Assert.Throws<InvalidDataException>(() => ModelResourceFootprint.MeasureRecipe(layout, recipe, excluded));
    }

    [Fact]
    public void Anomaly_smoke_uses_verified_component_excluded_denominator()
    {
        Assert.Equal(1d, AnomalyWorkflowService.PredictedSavingsPercent(1, 100, 0));
        Assert.Equal(5d, AnomalyWorkflowService.PredictedSavingsPercent(1, 100, 80));
        Assert.Null(AnomalyWorkflowService.PredictedSavingsPercent(20, 100, 80));
        Assert.Null(AnomalyWorkflowService.PredictedSavingsPercent(1, 80, 80));
    }

    [Fact]
    public void Conventional_weight_objective_uses_serialized_bytes()
    {
        var footprint = ModelResourceFootprint.Measure(120, new(), new Dictionary<string, ProtectedTensor>());

        Assert.Equal(120, footprint.OptimizationBytes);
        Assert.Equal(0, footprint.ExcludedComponentBytes);
    }

    [Fact]
    public void Verified_fixed_payload_changes_relative_but_not_absolute_savings()
    {
        var payload = new ProtectedTensor("Q8_0", "128,32", 80, new string('a', 64));
        var metadata = new GgufTensorReadResult
        {
            TensorNames = ["table", "trunk"],
            ProtectedTensors = new() { ["table"] = payload },
            TensorPayloadBytes = new() { ["table"] = 80, ["trunk"] = 20 }
        };
        var policy = new Dictionary<string, ProtectedTensor> { ["table"] = payload };
        var baseline = ModelResourceFootprint.Measure(120, metadata, policy);
        var candidate = ModelResourceFootprint.Measure(110, metadata, policy);

        Assert.Equal(10, baseline.OptimizationBytes - candidate.OptimizationBytes);
        Assert.Equal(0.25, (double)(baseline.OptimizationBytes - candidate.OptimizationBytes) / baseline.OptimizationBytes);
        Assert.Equal(110, candidate.SerializedBytes);
        Assert.Equal(20, candidate.NonComponentTensorPayloadBytes);
        Assert.Equal(10, candidate.SerializedOverheadBytes);
    }

    [Fact]
    public void Equal_size_and_type_do_not_substitute_for_payload_identity()
    {
        var payload = new ProtectedTensor("Q8_0", "128,32", 80, new string('a', 64));
        var metadata = new GgufTensorReadResult
        {
            ProtectedTensors = new() { ["table"] = payload with { Sha256 = new string('b', 64) } },
            TensorPayloadBytes = new() { ["table"] = 80 }
        };

        Assert.Throws<InvalidDataException>(() => ModelResourceFootprint.Measure(120, metadata,
            new Dictionary<string, ProtectedTensor> { ["table"] = payload }));
    }
}
