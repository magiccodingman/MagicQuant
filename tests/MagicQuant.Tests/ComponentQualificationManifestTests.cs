using System.Text.Json;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ComponentQualificationManifestTests
{
    private static readonly string NativeHash = new('a', 64);

    [Fact]
    public void Qualified_manifest_round_trips_with_exact_payload_identity()
    {
        var manifest = Create();
        var parsed = ComponentQualificationManifest.Read(manifest.Write());

        Assert.Equal(manifest.SelectedPayload!.Tensors["table"], parsed.SelectedPayload!.Tensors["table"]);
        Assert.Equal(manifest.SelectedConstructionIdentity, parsed.SelectedConstructionIdentity);
    }

    [Fact]
    public void Inconclusive_alternative_cannot_be_declared_the_winner()
    {
        var manifest = Create() with { Alternatives = [new("construction", 34, [])] };
        Assert.Throws<InvalidDataException>(() => manifest.Write());
    }

    [Fact]
    public void Same_layout_and_size_cannot_use_a_foreign_checkpoint_payload()
    {
        var valid = Create();
        var invalid = valid with { SelectedPayload = valid.SelectedPayload! with { AuthoritativeSourceSha256 = new string('b', 64) } };
        Assert.Throws<InvalidDataException>(() => invalid.Write());
    }

    [Fact]
    public void Confirmed_objective_projects_normalized_estimates_and_reconciles_measured_bytes()
    {
        var manifest = Create();
        var fixedComponent = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, manifest);
        var conventional = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytes);
        var metadata = new GgufTensorReadResult
        {
            ProtectedTensors = new(manifest.SelectedPayload!.Tensors),
            TensorPayloadBytes = new() { ["table"] = 34 }
        };

        Assert.NotEqual(conventional.Identity, fixedComponent.Identity);
        Assert.Equal(66, fixedComponent.ProjectNormalizedEstimate(100));
        Assert.Equal(66, fixedComponent.Measure(100, metadata).OptimizationBytes);
        Assert.Equal(100, conventional.Measure(100, new()).OptimizationBytes);
        Assert.Throws<ArgumentOutOfRangeException>(() => fixedComponent.ProjectNormalizedEstimate(34));
    }

    private static ComponentQualificationManifest Create()
    {
        var tensor = new ProtectedTensor("Q8_0", "32,1", 34, new string('d', 64));
        var selection = new QualifiedComponentPayload(NativeHash,
            new Dictionary<string, ProtectedTensor> { ["table"] = tensor }, JsonSerializer.SerializeToElement(new { }));
        return new(
            1, "table", NativeHash, new string('b', 64), new string('c', 64), new(0.01, 0.01, 0.01, 0.01),
            [new("balanced", "general")],
            [new("construction", 34, [new("balanced", "general", 0, 0, 0, 0, true, true, new string('e', 64))], ComponentQualificationManifest.PayloadIdentity(selection))],
            "construction", selection);
    }
}
