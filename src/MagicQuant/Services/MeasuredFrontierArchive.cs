using MagicQuant.Models;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;

namespace MagicQuant.Services;

internal static class MeasuredFrontierArchive
{
    public static bool HasValidMetrics(BenchmarkSnapshotRecord snapshot) =>
        snapshot.SizeBytes > 0 && double.IsFinite(snapshot.Kld) && snapshot.Kld >= 0d &&
        double.IsFinite(snapshot.Ppl) && snapshot.Ppl > 0d;

    public static IReadOnlyList<BenchmarkSnapshotRecord> Measurements(IEnumerable<BenchmarkSnapshotRecord> snapshots) =>
        snapshots.Where(HasValidMetrics)
            .GroupBy(x => TensorConfigIdentity.ToKey(x.Config), StringComparer.Ordinal)
            // Retain the last current observation, never select the most optimistic
            // repeated measurement merely because it has the lowest KLD.
            .Select(g => g.Last())
            .OrderBy(x => x.SizeBytes).ThenBy(x => x.Kld)
            .ToList();

    public static IReadOnlyList<BenchmarkSnapshotRecord> Frontier(IEnumerable<BenchmarkSnapshotRecord> snapshots) =>
        new FinalRealBenchmarkEliminationService().Eliminate(Measurements(snapshots)).Survivors;

    internal static IReadOnlyList<BenchmarkSnapshotRecord> Frontier(
        IEnumerable<BenchmarkSnapshotRecord> snapshots, MeasuredDiscoveryFootprints footprints) =>
        new FinalRealBenchmarkEliminationService().Eliminate(Measurements(snapshots), footprints).Survivors;
}

internal sealed record ContextualEvidenceResolution(
    Guid ObservationId, string Role, string ConfigKey, double? RecordedKld,
    string Status, BenchmarkSnapshotRecord? Snapshot);

internal sealed record ContextualMeasurementSet(
    IReadOnlyList<BenchmarkSnapshotRecord> Snapshots,
    IReadOnlyList<ContextualEvidenceResolution> Resolutions,
    BenchmarkSnapshotRecord? BestBeneficialProbe);

internal static class ContextualMeasurementReconciler
{
    public static async Task<ContextualMeasurementSet> ResolveAsync(
        IEnumerable<AnomalyProbeObservation> observations,
        Func<TensorConfig, CancellationToken, Task<BenchmarkSnapshotRecord?>> loadCurrentSnapshot,
        CancellationToken ct)
    {
        var resolutions = new List<ContextualEvidenceResolution>();
        var currentByKey = new Dictionary<string, BenchmarkSnapshotRecord?>(StringComparer.Ordinal);
        var beneficial = new List<(double Gain, BenchmarkSnapshotRecord Snapshot)>();

        foreach (var observation in observations.Where(x => x.IsContextualAnomalyProbe && !x.OldBf16Isolation && x.AllActiveGroupsExplicit))
        {
            // Accepted/classification describe the hypothesis, not whether either
            // measured artifact is useful on the size/KLD frontier.
            await ResolveSide(observation.ReferenceTensorCombo, observation.ReferenceTensorConfigKey,
                observation.ReferenceActualKld, "reference");
            var probe = await ResolveSide(observation.ProbeTensorCombo, observation.ProbeTensorConfigKey,
                observation.ActualKld, "probe");
            if (probe != null && observation.Accepted &&
                observation.RuleDirection == AnomalyRuleDirection.Beneficial.ToString())
                beneficial.Add((observation.ActualGainVsTwin, probe));

            async Task<BenchmarkSnapshotRecord?> ResolveSide(TensorCombo? combo, string recordedKey, double recordedKld, string role)
            {
                ct.ThrowIfCancellationRequested();
                if (combo == null)
                {
                    resolutions.Add(new(observation.Id, role, recordedKey, null, "missing_configuration", null));
                    return null;
                }

                var config = new TensorConfig(combo.BaseQuant, combo.Embeddings, combo.LmHead, combo.AttnQ,
                    combo.AttnKV, combo.AttnOutput, combo.FfnUpGate, combo.FfnDown, combo.MoeExperts, combo.MoeRouter);
                string key = TensorConfigIdentity.ToKey(config);
                if (!string.IsNullOrWhiteSpace(recordedKey) && !string.Equals(recordedKey, key, StringComparison.Ordinal))
                {
                    resolutions.Add(new(observation.Id, role, key, double.IsFinite(recordedKld) ? recordedKld : null,
                        "observation_configuration_mismatch", null));
                    return null;
                }

                if (!currentByKey.TryGetValue(key, out var snapshot))
                    currentByKey[key] = snapshot = await loadCurrentSnapshot(config, ct);

                string status = snapshot == null || !MeasuredFrontierArchive.HasValidMetrics(snapshot) ||
                    TensorConfigIdentity.ToKey(snapshot.Config) != key
                    ? "current_measurement_unavailable_or_incompatible"
                    : !double.IsFinite(recordedKld) || recordedKld < 0d ||
                      Math.Abs(snapshot.Kld - recordedKld) > Math.Max(1e-12d, Math.Abs(recordedKld) * 1e-9d)
                        ? "observation_kld_mismatch"
                        : "included";

                var included = status == "included" ? snapshot : null;
                resolutions.Add(new(observation.Id, role, key, double.IsFinite(recordedKld) ? recordedKld : null, status, included));
                return included;
            }
        }

        return new ContextualMeasurementSet(
            MeasuredFrontierArchive.Measurements(resolutions.Where(x => x.Snapshot != null).Select(x => x.Snapshot!)),
            resolutions,
            beneficial.OrderByDescending(x => x.Gain).ThenBy(x => x.Snapshot.Kld).Select(x => x.Snapshot).FirstOrDefault());
    }
}
