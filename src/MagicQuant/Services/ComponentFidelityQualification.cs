namespace MagicQuant.Services;

/// <summary>Thresholds are frozen before confirmation and shared across component alternatives.</summary>
internal sealed record ComponentFidelityLimits(
    double LocalKldUpperBound,
    double AbsoluteKldIncreaseUpperBound,
    double RelativePerplexityIncreaseUpperBound,
    double LocalTailKldUpperBound);

internal sealed record ComponentFidelityObservation(
    string Context,
    string Domain,
    double LocalKldUpperBound,
    double AbsoluteKldIncreaseUpperBound,
    double RelativePerplexityIncreaseUpperBound,
    double LocalTailKldUpperBound,
    bool EvidenceCompatible,
    bool PracticalChecksPassed);

internal sealed record ComponentFidelityAlternative(
    string ConstructionIdentity,
    long EncodedBytes,
    IReadOnlyList<ComponentFidelityObservation> Confirmation,
    string? PayloadIdentity = null);

internal sealed record ComponentFidelityDecision(string ConstructionIdentity, string Disposition);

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

        string? selected = null;
        var decisions = new List<ComponentFidelityDecision>();
        foreach (var alternative in alternatives.OrderBy(x => x.EncodedBytes).ThenBy(x => x.ConstructionIdentity, StringComparer.Ordinal))
        {
            var observed = alternative.Confirmation.Select(row => (row.Context, row.Domain)).ToHashSet();
            string disposition;
            if (!observed.SetEquals(required) || observed.Count != alternative.Confirmation.Count ||
                alternative.Confirmation.Any(row => !IsComparable(row)))
                disposition = "inconclusive";
            else if (alternative.Confirmation.Any(row =>
                         !row.PracticalChecksPassed ||
                         row.LocalKldUpperBound > limits.LocalKldUpperBound ||
                         row.AbsoluteKldIncreaseUpperBound > limits.AbsoluteKldIncreaseUpperBound ||
                         row.RelativePerplexityIncreaseUpperBound > limits.RelativePerplexityIncreaseUpperBound ||
                         row.LocalTailKldUpperBound > limits.LocalTailKldUpperBound))
                disposition = "failed";
            else
            {
                disposition = "passed";
                selected ??= alternative.ConstructionIdentity;
            }

            decisions.Add(new(alternative.ConstructionIdentity, disposition));
        }

        return (selected, decisions);
    }

    private static bool IsComparable(ComponentFidelityObservation row) =>
        row.EvidenceCompatible &&
        IsNonnegativeFinite(row.LocalKldUpperBound) &&
        IsNonnegativeFinite(row.LocalTailKldUpperBound) &&
        double.IsFinite(row.AbsoluteKldIncreaseUpperBound) &&
        double.IsFinite(row.RelativePerplexityIncreaseUpperBound);

    private static bool IsNonnegativeFinite(double value) => double.IsFinite(value) && value >= 0;
}
