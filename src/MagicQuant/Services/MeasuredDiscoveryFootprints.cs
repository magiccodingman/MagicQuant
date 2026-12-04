using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

/// <summary>Resource facts bound to measured artifacts and kept outside the numerical evidence identity.</summary>
internal sealed class MeasuredDiscoveryFootprints
{
    private readonly DiscoveryResourceObjective _objective;
    private readonly Dictionary<string, ModelResourceFootprint> _byEvidenceIdentity = new(StringComparer.Ordinal);

    internal MeasuredDiscoveryFootprints(DiscoveryResourceObjective objective) => _objective = objective;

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
        Add(evidence, after, serializedBytes, metadata);
        return _byEvidenceIdentity[evidence.IdentityHash];
    }

    internal void Add(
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
        if (_byEvidenceIdentity.TryGetValue(evidence.IdentityHash, out var prior) && prior != footprint)
            throw new InvalidDataException("Conflicting resource facts for one benchmark.");
        _byEvidenceIdentity[evidence.IdentityHash] = footprint;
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
