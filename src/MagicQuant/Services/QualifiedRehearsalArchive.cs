using System.Security.Cryptography;
using System.Text.Json;
using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record QualifiedSampleReceipt(
    int SchemaVersion, Guid ScratchLeaseId, string ObjectiveIdentity, string PayloadIdentity,
    string EvidenceIdentityHash, string ArtifactSha256, string MetricsSha256,
    string Baseline, string ConfigKey, string? AppliedImatrixSha256,
    long SerializedBytes, long ExcludedComponentBytes, long OptimizationBytes,
    long? NonComponentTensorPayloadBytes, long? SerializedOverheadBytes);

/// <summary>Replays comparable, retained measurements without reconstructing scratch artifacts.</summary>
internal static class QualifiedRehearsalArchive
{
    internal const string ReceiptFile = "qualified-resource-footprint.json";
    internal const string MetricsFile = "bench_metrics.json";

    internal static async Task WriteFrontierAsync(
        string currentDirectory, ComponentQualificationManifest qualification,
        DiscoveryResourceObjective objective, CancellationToken ct)
    {
        string root = Path.GetDirectoryName(currentDirectory)!;
        var current = await ReadAsync(currentDirectory, ct);
        if (!IsSameEvaluation(current.Result, current.Result))
            throw new InvalidDataException("The current qualified measurement lacks a comparable numerical route.");

        var footprints = new MeasuredDiscoveryFootprints(objective);
        var snapshots = new List<BenchmarkSnapshotRecord>();

        var completedDirectories = Directory.EnumerateDirectories(root)
            .Where(directory => File.Exists(Path.Combine(directory, ReceiptFile)))
            .OrderBy(directory => directory == currentDirectory)
            .ThenBy(directory => File.GetLastWriteTimeUtc(Path.Combine(directory, ReceiptFile)))
            .ThenBy(directory => directory, StringComparer.Ordinal);
        foreach (string directory in completedDirectories)
        {
            ct.ThrowIfCancellationRequested();
            var (receipt, result) = await ReadAsync(directory, ct);
            if (!IsSameEvaluation(result, current.Result) ||
                receipt.AppliedImatrixSha256 != current.Receipt.AppliedImatrixSha256)
                continue;

            var baseline = BaselineQuants.ResolveBuiltInStandardBaseline(receipt.Baseline)
                ?? throw new InvalidDataException("The qualified rehearsal receipt uses an unknown built-in baseline.");
            var quant = HybridQuant.CreatePureBaseline(baseline);
            var config = (TensorConfig)quant;
            if (receipt.ConfigKey != TensorConfigIdentity.ToKey(config))
                throw new InvalidDataException("The qualified rehearsal receipt does not describe its recorded carrier.");

            footprints.AddRetained(result.Evidence!, receipt, QualifiedCloneRequest.Identity(qualification));
            snapshots.Add(new BenchmarkSnapshotRecord
            {
                EvidenceIdentityHash = receipt.EvidenceIdentityHash, Config = config, Quant = quant,
                DisplayName = baseline.Names[0], SizeBytes = result.ModelSizeBytes!.Value,
                Kld = result.Perplexity["general"].Kld!.Value, Ppl = result.Perplexity["general"].Ppl
            });
        }

        // Replay the current observation last so repetition never selects the most optimistic result.
        var frontier = MeasuredFrontierArchive.Frontier(snapshots, footprints);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(currentDirectory, "qualified-frontier.json"), new
        {
            SchemaVersion = 1,
            ObjectiveIdentity = objective.Identity,
            ComparableMeasurements = snapshots.Count,
            Frontier = frontier.Select(row => new
            {
                row.DisplayName, ConfigKey = TensorConfigIdentity.ToKey(row.Config), row.EvidenceIdentityHash,
                SerializedBytes = row.SizeBytes, OptimizationBytes = footprints.GetOptimizationBytes(row), row.Kld, row.Ppl
            }).ToArray()
        }, ct);
    }

    internal static async Task<(QualifiedSampleReceipt Receipt, BenchmarkResult Result)> ReadAsync(string directory, CancellationToken ct)
    {
        var receipt = JsonSerializer.Deserialize<QualifiedSampleReceipt>(
            await File.ReadAllTextAsync(Path.Combine(directory, ReceiptFile), ct))
            ?? throw new InvalidDataException("Qualified rehearsal receipt is empty.");
        byte[] metrics = await File.ReadAllBytesAsync(Path.Combine(directory, MetricsFile), ct);
        var result = JsonSerializer.Deserialize<BenchmarkResult>(metrics);
        if (receipt.SchemaVersion != 1 || receipt.ScratchLeaseId == Guid.Empty ||
            !string.Equals(receipt.MetricsSha256, Convert.ToHexStringLower(SHA256.HashData(metrics)), StringComparison.Ordinal) ||
            result?.Evidence is not { } evidence || evidence.IdentityHash != receipt.EvidenceIdentityHash ||
            evidence.QualifiedPayloadIdentity != receipt.PayloadIdentity ||
            evidence.ModelSha256 != receipt.ArtifactSha256 || evidence.SchemaVersion != BenchmarkEvidenceService.SchemaVersion ||
            evidence.Domains == null || evidence.Domains.Values.Any(domain => domain == null) ||
            evidence.IdentityHash != BenchmarkEvidenceService.ComputeIdentityHash(evidence) ||
            !BenchmarkEvidenceService.HasValidMetrics(result, ["general"], requireKld: true) ||
            !IsDigest(evidence.ModelSha256) || !IsDigest(evidence.RecipeHash) ||
            (evidence.ImatrixApplied ? !IsDigest(receipt.AppliedImatrixSha256) : receipt.AppliedImatrixSha256 != null) ||
            receipt.SerializedBytes <= 0 || result.ModelSizeBytes != (ulong)receipt.SerializedBytes)
            throw new InvalidDataException("The retained benchmark and qualified footprint receipt do not agree.");

        return (receipt, result);
    }

    private static bool IsDigest(string? value) => value is { Length: 64 } && value.All(Uri.IsHexDigit);

    private static bool IsSameEvaluation(BenchmarkResult left, BenchmarkResult right)
    {
        var l = left.Evidence!;
        var r = right.Evidence!;
        return l.CompareLogits && r.CompareLogits && !l.SaveLogits && !r.SaveLogits &&
               l.NativeSourceSha256 == r.NativeSourceSha256 && l.EvaluatorHash == r.EvaluatorHash &&
               l.ExecutionPolicyHash == r.ExecutionPolicyHash && l.TokenTarget == r.TokenTarget &&
               !l.AllowIndependentGpuTopology && !r.AllowIndependentGpuTopology && l.ImatrixApplied == r.ImatrixApplied &&
               left.LlamaBench?.Ngl is int leftNgl && leftNgl == right.LlamaBench?.Ngl &&
               l.Domains.TryGetValue("general", out var generalLeft) &&
               r.Domains.TryGetValue("general", out var generalRight) &&
               generalLeft.CorpusSha256 == generalRight.CorpusSha256 &&
               generalLeft.ReferenceDefinitionHash == generalRight.ReferenceDefinitionHash &&
               !string.IsNullOrEmpty(generalLeft.ReferenceLogitsSha256) &&
               generalLeft.ReferenceLogitsSha256 == generalRight.ReferenceLogitsSha256;
    }
}
