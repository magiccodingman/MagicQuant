namespace MagicQuant.Services;

/// <summary>Thresholds are frozen before confirmation and shared across component alternatives.</summary>
internal sealed record ComponentFidelityLimits(
    double LocalKldUpperBound,
    double AbsoluteKldIncreaseUpperBound,
    double RelativePerplexityIncreaseUpperBound,
    double LocalTailKldUpperBound,
    bool RequireDeploymentBenefitEvidence = false);

internal sealed record ComponentFidelityObservation(
    string Context,
    string Domain,
    double LocalKldUpperBound,
    double AbsoluteKldIncreaseUpperBound,
    double RelativePerplexityIncreaseUpperBound,
    double LocalTailKldUpperBound,
    bool EvidenceCompatible,
    bool PracticalChecksPassed,
    string? EvidenceIdentity = null);

/// <summary>Deployment reading from the frozen evaluation scope for one alternative.</summary>
internal sealed record ComponentDeploymentBenefit(string EvidenceIdentity, bool MeetsRequiredBenefit);

internal sealed record ComponentFidelityAlternative(
    string ConstructionIdentity,
    long EncodedBytes,
    IReadOnlyList<ComponentFidelityObservation> Confirmation,
    string? PayloadIdentity = null,
    ComponentDeploymentBenefit? DeploymentBenefit = null);

internal sealed record ComponentFidelityDecision(string ConstructionIdentity, string Disposition, IReadOnlyList<string> Reasons);

internal static class ComponentFidelityQualification
{
    public static (string? Selected, IReadOnlyList<ComponentFidelityDecision> Decisions) Select(
        IReadOnlyCollection<(string Context, string Domain)> requiredCells,
        ComponentFidelityLimits limits,
        IReadOnlyCollection<ComponentFidelityAlternative> alternatives)
    {
        var required = requiredCells.ToHashSet();
        if (required.Count == 0 || required.Count != requiredCells.Count ||
            required.Any(cell => string.IsNullOrWhiteSpace(cell.Context) || string.IsNullOrWhiteSpace(cell.Domain)))
            throw new ArgumentException("The confirmation panel must define unique context and domain cells.", nameof(requiredCells));
        if (alternatives.Any(alternative => string.IsNullOrWhiteSpace(alternative.ConstructionIdentity) || alternative.EncodedBytes <= 0) ||
            alternatives.Select(alternative => alternative.ConstructionIdentity).Distinct(StringComparer.Ordinal).Count() != alternatives.Count)
            throw new ArgumentException("Alternatives must have positive byte counts and unique construction identities.", nameof(alternatives));
        if (!IsNonnegativeFinite(limits.LocalKldUpperBound) ||
            !IsNonnegativeFinite(limits.AbsoluteKldIncreaseUpperBound) ||
            !IsNonnegativeFinite(limits.RelativePerplexityIncreaseUpperBound) ||
            !IsNonnegativeFinite(limits.LocalTailKldUpperBound))
            throw new ArgumentException("Fidelity bounds must be finite and nonnegative.", nameof(limits));

        var reusedEvidence = alternatives.SelectMany(alternative => alternative.Confirmation)
            .Where(row => IsDigest(row.EvidenceIdentity))
            .GroupBy(row => row.EvidenceIdentity!, StringComparer.OrdinalIgnoreCase)
            .Where(group => group.Count() > 1)
            .Select(group => group.Key)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        var reusedDeploymentEvidence = alternatives.Select(alternative => alternative.DeploymentBenefit?.EvidenceIdentity)
            .OfType<string>()
            .GroupBy(identity => identity, StringComparer.OrdinalIgnoreCase)
            .Where(group => group.Count() > 1)
            .Select(group => group.Key)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        string? selected = null;
        var decisions = new List<ComponentFidelityDecision>();
        foreach (var alternative in alternatives.OrderBy(x => x.EncodedBytes).ThenBy(x => x.ConstructionIdentity, StringComparer.Ordinal))
        {
            var observed = alternative.Confirmation.Select(row => (row.Context, row.Domain)).ToHashSet();
            var incomplete = new List<string>();
            var failures = new List<string>();
            if (!observed.SetEquals(required) || observed.Count != alternative.Confirmation.Count)
                incomplete.Add("Confirmation does not cover each required context/domain cell exactly once.");

            if (limits.RequireDeploymentBenefitEvidence)
            {
                var deployment = alternative.DeploymentBenefit;
                if (deployment == null || !IsDigest(deployment.EvidenceIdentity) ||
                    reusedDeploymentEvidence.Contains(deployment.EvidenceIdentity))
                    incomplete.Add("Missing or reused deployment benefit evidence.");
                else if (!deployment.MeetsRequiredBenefit)
                    failures.Add("Measured deployment benefit did not meet the frozen policy.");
            }

            foreach (var row in alternative.Confirmation)
            {
                string cell = $"{row.Context}/{row.Domain}";
                if (!IsDigest(row.EvidenceIdentity) || reusedEvidence.Contains(row.EvidenceIdentity!))
                {
                    incomplete.Add($"{cell}: missing or reused evaluation identity.");
                    continue;
                }

                if (!required.Contains((row.Context, row.Domain)))
                    continue;
                if (!IsComparable(row))
                {
                    incomplete.Add($"{cell}: incompatible evidence or invalid numerical bound.");
                    continue;
                }

                if (!row.PracticalChecksPassed)
                    failures.Add($"{cell}: practical checks failed.");
                if (row.LocalKldUpperBound > limits.LocalKldUpperBound)
                    failures.Add($"{cell}: local KLD bound exceeded.");
                if (row.AbsoluteKldIncreaseUpperBound > limits.AbsoluteKldIncreaseUpperBound)
                    failures.Add($"{cell}: absolute KLD increase bound exceeded.");
                if (row.RelativePerplexityIncreaseUpperBound > limits.RelativePerplexityIncreaseUpperBound)
                    failures.Add($"{cell}: relative perplexity increase bound exceeded.");
                if (row.LocalTailKldUpperBound > limits.LocalTailKldUpperBound)
                    failures.Add($"{cell}: local tail KLD bound exceeded.");
            }

            string disposition = failures.Count > 0 ? "failed" : incomplete.Count > 0 ? "inconclusive" : "passed";
            if (disposition == "passed")
                selected ??= alternative.ConstructionIdentity;

            decisions.Add(new(alternative.ConstructionIdentity, disposition, incomplete.Concat(failures).ToArray()));
        }

        return (selected, decisions);
    }

    private static bool IsComparable(ComponentFidelityObservation row) =>
        row.EvidenceCompatible &&
        IsNonnegativeFinite(row.LocalKldUpperBound) &&
        IsNonnegativeFinite(row.LocalTailKldUpperBound) &&
        double.IsFinite(row.AbsoluteKldIncreaseUpperBound) &&
        double.IsFinite(row.RelativePerplexityIncreaseUpperBound);

    private static bool IsDigest(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);

    private static bool IsNonnegativeFinite(double value) => double.IsFinite(value) && value >= 0;
}
