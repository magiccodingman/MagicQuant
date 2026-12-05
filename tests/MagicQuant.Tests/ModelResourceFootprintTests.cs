using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ModelResourceFootprintTests
{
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
