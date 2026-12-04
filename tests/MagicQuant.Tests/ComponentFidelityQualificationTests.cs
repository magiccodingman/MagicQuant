using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ComponentFidelityQualificationTests
{
    private static readonly ComponentFidelityLimits Limits = new(0.01, 0.01, 0.01, 0.02);

    [Fact]
    public void Chooses_smallest_passing_payload_without_assuming_monotone_damage()
    {
        var good = new ComponentFidelityObservation("balanced", "general", 0.002, -0.001, 0, 0.005, true, true);
        var result = ComponentFidelityQualification.Select([("balanced", "general")], Limits,
        [
            new("oversized", 600, [good]),
            new("smallest", 100, [good with { LocalKldUpperBound = 0.02 }]),
            new("middle", 400, [good]),
            new("unmeasured", 50, [])
        ]);

        Assert.Equal("middle", result.Selected);
        Assert.Equal(["inconclusive", "failed", "passed", "passed"], result.Decisions.Select(x => x.Disposition));
    }

    [Fact]
    public void Incompatible_or_missing_cells_do_not_qualify()
    {
        var row = new ComponentFidelityObservation("balanced", "general", 0, 0, 0, 0, true, true);
        var result = ComponentFidelityQualification.Select([("balanced", "general"), ("balanced", "code")], Limits,
        [
            new("missing", 400, [row]),
            new("wrong-route", 500, [row, row with { Domain = "code", EvidenceCompatible = false }])
        ]);

        Assert.Null(result.Selected);
        Assert.All(result.Decisions, decision => Assert.Equal("inconclusive", decision.Disposition));
    }
}
