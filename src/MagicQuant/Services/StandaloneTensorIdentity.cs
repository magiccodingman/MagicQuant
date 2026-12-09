namespace MagicQuant.Services;

internal sealed record StandaloneTensorIdentity(string ArtifactSha256, string MetadataSha256, string EffectiveTensorSha256)
{
    internal const string FileName = "standalone-tensor-identity.json";

    public static StandaloneTensorIdentity Create(IndexedTensorSource artifact, GgufTensorReadResult metadata)
    {
        if (metadata.MetadataSha256 is not { Length: 64 } hash || !hash.All(Uri.IsHexDigit) ||
            metadata.SplitCount is > 1)
            throw new InvalidDataException("Standalone tensor equivalence requires complete unsplit GGUF metadata.");
        string effective = BenchmarkEvidenceService.HashJson(artifact.Tensors.OrderBy(t => t.Name, StringComparer.Ordinal)
            .Select(t => new { t.Name, t.Type, t.Shape, t.Length, t.Sha256 }));
        return new(artifact.Sha256, hash, effective);
    }

    public bool HasSameEffectiveContent(StandaloneTensorIdentity other) =>
        MetadataSha256 == other.MetadataSha256 && EffectiveTensorSha256 == other.EffectiveTensorSha256;
}
