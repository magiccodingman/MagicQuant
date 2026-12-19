using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

/// <summary>Resource facts bound to measured artifacts and kept outside the numerical evidence identity.</summary>
internal sealed class MeasuredDiscoveryFootprints
{
    private readonly DiscoveryResourceObjective _objective;
    private readonly Dictionary<string, (long SerializedBytes, long OptimizationBytes)> _byEvidenceIdentity = new(StringComparer.Ordinal);

    internal MeasuredDiscoveryFootprints(DiscoveryResourceObjective objective) => _objective = objective;

    internal static async Task<ModelResourceFootprint> CaptureExactSourceAsync(
        BenchmarkResult measurement, string path, GgufTensorReadResult source, SourceTensorPreservation policy,
        GgufMetadataReader reader, string workingDirectory, CancellationToken ct)
    {
        var evidence = measurement.Evidence
            ?? throw new InvalidDataException("The source-preserved clone has no numerical benchmark evidence.");
        RepositoryCloneManifestService.VerifySourcePreservation(policy, evidence.NativeSourceSha256, Config.FreezeTensorNames);
        var actual = await reader.ReadAsync(path, workingDirectory, ct, protectedNames: source.ProtectedTensors.Keys.ToArray());
        QuantizationService.EnsureProtectedOutputMatches(source, actual);
        var footprint = ModelResourceFootprint.Measure(new FileInfo(path).Length, actual,
            ModelResourceFootprint.ResolveExactSourceComponent(source, policy.ExactComponentNames ?? policy.ExactNames));
        string artifactHash = await BenchmarkEvidenceService.HashBenchmarkArtifactAsync(path, ct);
        if (!string.Equals(artifactHash, evidence.ModelSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The source-preserved clone footprint describes a different artifact from the benchmark.");
        _ = SourcePreservationResourceReceipt.FromMeasurement(measurement, footprint);
        return footprint;
    }

    internal async Task<ModelResourceFootprint> CaptureAsync(
        BenchmarkEvidenceManifest evidence, string path, GgufMetadataReader reader, string workingDirectory,
        CancellationToken cancellationToken)
    {
        string before = await BenchmarkEvidenceService.HashFileAsync(path, cancellationToken);
        if (!string.Equals(before, evidence.ModelSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Cannot measure a different artifact from the numerical benchmark.");

        var metadata = await reader.ReadAsync(path, workingDirectory, cancellationToken,
            protectedNames: _objective.ExcludedTensorNames);
        long serializedBytes = new FileInfo(path).Length;
        string after = await BenchmarkEvidenceService.HashFileAsync(path, cancellationToken);
        return Add(evidence, after, serializedBytes, metadata);
    }

    internal ModelResourceFootprint Add(
        BenchmarkEvidenceManifest evidence,
        string artifactSha256,
        long serializedBytes,
        GgufTensorReadResult metadata)
    {
        if (string.IsNullOrWhiteSpace(evidence.IdentityHash) ||
            evidence.IdentityHash != BenchmarkEvidenceService.ComputeIdentityHash(evidence) ||
            artifactSha256.Length != 64 ||
            !artifactSha256.All(Uri.IsHexDigit) ||
            !string.Equals(evidence.ModelSha256, artifactSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The footprint and numerical benchmark must describe the same physical artifact.");

        _objective.ValidateAuthoritativeSource(evidence.NativeSourceSha256);
        var footprint = _objective.Measure(serializedBytes, metadata);
        Register(evidence.IdentityHash, footprint.SerializedBytes, footprint.OptimizationBytes);
        return footprint;
    }

    internal void AddRetained(BenchmarkEvidenceManifest evidence, QualifiedSampleReceipt receipt, string payloadIdentity)
    {
        _objective.ValidateAuthoritativeSource(evidence.NativeSourceSha256);
        if (receipt.ObjectiveIdentity != _objective.Identity || receipt.PayloadIdentity != payloadIdentity ||
            receipt.EvidenceIdentityHash != evidence.IdentityHash || receipt.ArtifactSha256 != evidence.ModelSha256 ||
            receipt.SerializedBytes <= 0 || receipt.ExcludedComponentBytes <= 0 || receipt.OptimizationBytes <= 0 ||
            receipt.OptimizationBytes != _objective.ProjectNormalizedEstimate(receipt.SerializedBytes) ||
            receipt.SerializedBytes - receipt.OptimizationBytes != receipt.ExcludedComponentBytes)
            throw new InvalidDataException("Retained footprint does not match this qualified resource objective.");
        if ((receipt.NonComponentTensorPayloadBytes == null) != (receipt.SerializedOverheadBytes == null) ||
            (receipt.NonComponentTensorPayloadBytes is long other &&
             (other < 0 || other > receipt.OptimizationBytes ||
              receipt.SerializedOverheadBytes != receipt.OptimizationBytes - other)))
            throw new InvalidDataException("Retained tensor payload and overhead do not reconcile with the qualified resource objective.");
        Register(evidence.IdentityHash, receipt.SerializedBytes, receipt.OptimizationBytes);
    }

    internal void Register(string identity, long serializedBytes, long optimizationBytes)
    {
        var fact = (serializedBytes, optimizationBytes);
        if (_byEvidenceIdentity.TryGetValue(identity, out var prior) && prior != fact)
            throw new InvalidDataException("Conflicting resource facts for one benchmark.");
        _byEvidenceIdentity[identity] = fact;
    }

    internal ulong GetOptimizationBytes(BenchmarkSnapshotRecord snapshot)
    {
        if (snapshot.EvidenceIdentityHash is not { } identity ||
            !_byEvidenceIdentity.TryGetValue(identity, out var footprint) ||
            checked((ulong)footprint.SerializedBytes) != snapshot.SizeBytes)
            throw new InvalidDataException($"Verified footprint is missing or incompatible for '{snapshot.DisplayName}'.");
        return checked((ulong)footprint.OptimizationBytes);
    }
}
