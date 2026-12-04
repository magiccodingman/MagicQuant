using System.Text.Json;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ComponentRecipeNormalizationTests
{
    private static readonly ProtectedTensor Table = new("Q8_0", "32,1", 34, new string('c', 64));
    private static readonly QualifiedComponentPayload Component = new(new string('a', 64),
        new Dictionary<string, ProtectedTensor> { ["table"] = Table }, JsonSerializer.SerializeToElement(new { }));

    [Fact]
    public void Component_only_recipe_contributes_assignment_but_cannot_be_a_carrier()
    {
        var donor = Create(ComponentDonorEligibility.ComponentOnly);
        Assert.Equal("Q5_0", ComponentRecipeNormalization.ExtractComponent(donor, ["table"])["table"]);
        Assert.Throws<InvalidOperationException>(() => ComponentRecipeNormalization.Normalize(donor, CreateSource(), Component));
    }

    [Fact]
    public void Normalization_preserves_original_assignments_and_unrelated_q8()
    {
        var donor = Create(ComponentDonorEligibility.ComponentAndDiscovery);
        var normalized = ComponentRecipeNormalization.Normalize(donor, CreateSource(), Component);

        Assert.Equal(donor.OriginalArtifactIdentity, normalized.OriginalArtifactIdentity);
        Assert.NotEqual(donor.OriginalArtifactIdentity, normalized.Identity);
        Assert.Equal("Q5_0", donor.OriginalTensorAssignments["table"]);
        Assert.Equal("Q8_0", normalized.EffectiveTensorAssignments["table"]);
        Assert.Equal("Q8_0", normalized.EffectiveTensorAssignments["other"]);
        Assert.Equal("MXFP4", normalized.EffectiveTensorAssignments["frozen"]);
    }

    private static ExternalComponentRecipe Create(ComponentDonorEligibility mode) =>
        new("donor", new Dictionary<string, string>
        {
            ["table"] = "Q5_0", ["other"] = "Q8_0", ["frozen"] = "Q4_0"
        }, mode);

    private static GgufTensorReadResult CreateSource() => new()
    {
        TensorNames = ["table", "other", "frozen"],
        ProtectedTensors = new() { ["frozen"] = Table with { Scheme = "MXFP4" } }
    };
}
