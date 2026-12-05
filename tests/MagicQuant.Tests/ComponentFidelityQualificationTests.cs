using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class ComponentFidelityQualificationTests
{
    private static readonly ComponentFidelityLimits Limits = new(0.01, 0.01, 0.01, 0.02);

    [Fact]
    public void Required_deployment_benefit_prevents_size_only_selection()
    {
        var row = new ComponentFidelityObservation("balanced", "general", 0, 0, 0, 0, true, true, new string('a', 64));
        var shared = new ComponentDeploymentBenefit(new string('f', 64), true);
        var alternatives = new ComponentFidelityAlternative[]
        {
            new("download-only", 100, [row], DeploymentBenefit: new(new string('e', 64), false)),
            new("missing", 110, [row with { EvidenceIdentity = new string('b', 64) }]),
            new("shared-first", 120, [row with { EvidenceIdentity = new string('c', 64) }], DeploymentBenefit: shared),
            new("shared-second", 130, [row with { EvidenceIdentity = new string('d', 64) }], DeploymentBenefit: shared),
            new("verified", 140, [row with { EvidenceIdentity = new string('1', 64) }],
                DeploymentBenefit: new(new string('2', 64), true))
        };

        var result = ComponentFidelityQualification.Select([("balanced", "general")],
            Limits with { RequireDeploymentBenefitEvidence = true }, alternatives);

        Assert.Equal("verified", result.Selected);
        Assert.Equal(["failed", "inconclusive", "inconclusive", "inconclusive", "passed"],
            result.Decisions.Select(x => x.Disposition));
        Assert.Equal("download-only", ComponentFidelityQualification.Select(
            [("balanced", "general")], Limits, alternatives).Selected);
    }

    [Fact]
    public void Chooses_smallest_passing_payload_without_assuming_monotone_damage()
    {
        var good = new ComponentFidelityObservation("balanced", "general", 0.002, -0.001, 0, 0.005, true, true, new string('a', 64));
        var result = ComponentFidelityQualification.Select([("balanced", "general")], Limits,
        [
            new("oversized", 600, [good]),
            new("smallest", 100, [good with { LocalKldUpperBound = 0.02, EvidenceIdentity = new string('b', 64) }]),
            new("middle", 400, [good with { EvidenceIdentity = new string('c', 64) }]),
            new("unmeasured", 50, [])
        ]);

        Assert.Equal("middle", result.Selected);
        Assert.Equal(["inconclusive", "failed", "passed", "passed"], result.Decisions.Select(x => x.Disposition));
    }

    [Fact]
    public void Reused_evidence_cannot_fill_multiple_cells_or_alternatives()
    {
        var row = new ComponentFidelityObservation("balanced", "general", 0, 0, 0, 0, true, true, new string('a', 64));
        var result = ComponentFidelityQualification.Select([("balanced", "general"), ("balanced", "code")], Limits,
        [
            new("repeated", 100, [row, row with { Domain = "code" }]),
            new("incomplete-failure", 200, [row with { EvidenceIdentity = new string('b', 64), LocalKldUpperBound = 0.02 }])
        ]);
        Assert.Null(result.Selected);
        Assert.Equal(["inconclusive", "failed"], result.Decisions.Select(decision => decision.Disposition));
        Assert.Contains(result.Decisions[0].Reasons, reason => reason.Contains("reused", StringComparison.Ordinal));
        Assert.Contains(result.Decisions[1].Reasons, reason => reason.Contains("bound exceeded", StringComparison.Ordinal));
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
