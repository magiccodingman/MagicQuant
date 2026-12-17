using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public class FinalistSizeTests
{
    [Fact]
    public void Engram_uses_exact_component_before_rounding()
    {
        const ulong total = 43_380_321_088;
        const ulong component = 20_480_458_756;
        Assert.True(FinalSurvivorSelectionCliService.ShowEngram(component, ["per_layer_token_embd.weight"]));
        Assert.Equal("43.38", ArtifactSizeDisplay.ToGB(total));
        Assert.Equal("22.90", ArtifactSizeDisplay.ExcludingComponent(total, component));
        Assert.Equal("1.00", ArtifactSizeDisplay.ExcludingComponent(2_005_100_000, 1_004_900_000));
        Assert.Equal("n/a", ArtifactSizeDisplay.ExcludingComponent(1, component));
    }

    [Fact]
    public void Ordinary_or_unmeasured_components_keep_one_column()
    {
        Assert.False(FinalSurvivorSelectionCliService.ShowEngram(0, ["engram.weight"]));
        Assert.False(FinalSurvivorSelectionCliService.ShowEngram(100, []));
        Assert.False(FinalSurvivorSelectionCliService.ShowEngram(100, ["engram.weight", "output.weight"]));
    }
}
