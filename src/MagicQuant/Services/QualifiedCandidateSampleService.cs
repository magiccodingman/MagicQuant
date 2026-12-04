using MagicQuant.Models;
using MagicQuant.Runtime;
using MQ.DB.Models;
using MQ.DB;

namespace MagicQuant.Services;

/// <summary>One bounded construction and measurement, with durable evidence outside the leased GGUF.</summary>
internal sealed class QualifiedCandidateSampleService(QuantizationService quantizer, BenchmarkService benchmarker)
{
    internal async Task<BenchmarkResult> RunAsync(
        HybridQuant quant, ComponentQualificationManifest qualification, string componentPath,
        string evidenceRoot, string corpusPath, string referenceLogitsDirectory,
        long maximumArtifactBytes, int tokenTarget, CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokenTarget);
        if ((quant.Tensors?.Count ?? 0) != 0 || quant.BaseQuant.IsExternalRepositoryBaseline)
            throw new InvalidOperationException("The qualified rehearsal currently accepts a built-in carrier.");
        if (!File.Exists(corpusPath))
            throw new FileNotFoundException("Qualified candidate corpus is missing.", corpusPath);
        if (!Directory.Exists(referenceLogitsDirectory))
            throw new DirectoryNotFoundException("Qualified candidate reference logits are missing.");
        BenchmarkService.EnsureQualifiedCandidateBenchmarkRoute();

        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, RunCancellation.Token);
        using var cancellationScope = RunCancellation.Use(linked.Token);
        var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
        string directory = Path.Combine(Path.GetFullPath(evidenceRoot), objective.Identity, Guid.NewGuid().ToString("N"));
        string payloadIdentity = QualifiedCloneRequest.Identity(qualification);
        await BenchmarkEvidenceService.CreateAsync(quant, string.Empty, directory, referenceLogitsDirectory,
            ["general"], tokenTarget, allowIndependentGpuTopology: false, ct: linked.Token,
            corpusOverrides: new Dictionary<string, string> { ["general"] = corpusPath }, qualifiedPayloadIdentity: payloadIdentity);

        var (lease, footprint) = await quantizer.BuildQualifiedCandidateLeaseAsync(
            quant, componentPath, qualification, maximumArtifactBytes, linked.Token);
        await using var artifactLifetime = lease;
        if (PathSafety.Contains(lease.LeaseDirectory, directory))
            throw new InvalidOperationException("Qualified measurements must be retained outside the candidate lease.");

        string artifactSha256 = await BenchmarkEvidenceService.HashFileAsync(lease.GgufPath, linked.Token);
        var result = await benchmarker.RunQualifiedCandidateBenchmarkAsync(
            quant, lease.GgufPath, directory, referenceLogitsDirectory, corpusPath, tokenTarget, payloadIdentity);
        var evidence = result.Evidence ?? throw new InvalidDataException("Qualified candidate benchmark lacks numerical evidence.");
        objective.ValidateAuthoritativeSource(evidence.NativeSourceSha256);
        if (!string.Equals(evidence.ModelSha256, artifactSha256, StringComparison.Ordinal) ||
            result.ModelSizeBytes != checked((ulong)footprint.SerializedBytes))
            throw new InvalidDataException("The qualified candidate benchmark does not match its serialized footprint.");

        string metricsHash = await BenchmarkEvidenceService.HashFileAsync(
            Path.Combine(directory, QualifiedRehearsalArchive.MetricsFile), linked.Token);
        var receipt = new QualifiedSampleReceipt(1, lease.LeaseId, objective.Identity,
            payloadIdentity, evidence.IdentityHash, evidence.ModelSha256, metricsHash,
            quant.BaseQuant.Names[0], TensorConfigIdentity.ToKey((TensorConfig)quant),
            evidence.ImatrixApplied ? await ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync(linked.Token) : null,
            footprint.SerializedBytes, footprint.ExcludedComponentBytes, footprint.OptimizationBytes,
            footprint.NonComponentTensorPayloadBytes, footprint.SerializedOverheadBytes);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory, QualifiedRehearsalArchive.ReceiptFile), receipt, linked.Token);
        await QualifiedRehearsalArchive.WriteFrontierAsync(directory, qualification, objective, linked.Token);
        return result;
    }
}
