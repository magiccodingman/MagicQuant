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
    bool PracticalChecksPassed,
    string? EvidenceIdentity = null);

internal sealed record ComponentFidelityAlternative(
    string ConstructionIdentity,
    long EncodedBytes,
    IReadOnlyList<ComponentFidelityObservation> Confirmation,
    string? PayloadIdentity = null);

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

        string? selected = null;
        var decisions = new List<ComponentFidelityDecision>();
        foreach (var alternative in alternatives.OrderBy(x => x.EncodedBytes).ThenBy(x => x.ConstructionIdentity, StringComparer.Ordinal))
        {
            var observed = alternative.Confirmation.Select(row => (row.Context, row.Domain)).ToHashSet();
            var reasons = new List<string>();
            if (!observed.SetEquals(required) || observed.Count != alternative.Confirmation.Count)
                reasons.Add("Confirmation does not cover each required context/domain cell exactly once.");
            foreach (var row in alternative.Confirmation.Where(row => !IsComparable(row)))
                reasons.Add($"{row.Context}/{row.Domain}: incompatible evidence or invalid numerical bound.");

            string disposition = "inconclusive";
            if (reasons.Count == 0)
            {
                foreach (var row in alternative.Confirmation)
                {
                    string cell = $"{row.Context}/{row.Domain}";
                    if (!row.PracticalChecksPassed)
                        reasons.Add($"{cell}: practical checks failed.");
                    if (row.LocalKldUpperBound > limits.LocalKldUpperBound)
                        reasons.Add($"{cell}: local KLD bound exceeded.");
                    if (row.AbsoluteKldIncreaseUpperBound > limits.AbsoluteKldIncreaseUpperBound)
                        reasons.Add($"{cell}: absolute KLD increase bound exceeded.");
                    if (row.RelativePerplexityIncreaseUpperBound > limits.RelativePerplexityIncreaseUpperBound)
                        reasons.Add($"{cell}: relative perplexity increase bound exceeded.");
                    if (row.LocalTailKldUpperBound > limits.LocalTailKldUpperBound)
                        reasons.Add($"{cell}: local tail KLD bound exceeded.");
                }

                disposition = reasons.Count == 0 ? "passed" : "failed";
                if (reasons.Count == 0)
                    selected ??= alternative.ConstructionIdentity;
            }

            decisions.Add(new(alternative.ConstructionIdentity, disposition, reasons));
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
