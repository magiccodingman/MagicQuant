using System.Text.Json;

namespace MagicQuant.Services;

// Persist outside the release tree so that cleaning generated metadata cannot discard restart evidence.
internal sealed record MeasuredExportProof(string Contract, string Stamp, string ArtifactSha256,
    long Bytes, long? Excluded, long? Other, string Digest,
    Dictionary<string, string>? TensorTypes, string? Preservation, Dictionary<string, long>? TensorBytes)
{
    private string Checksum() => BenchmarkEvidenceService.HashJson(this with { Digest = "" });

    internal static MeasuredExportProof? Capture(string path, string contract, string sha256, ModelResourceFootprint? footprint,
        Dictionary<string, string>? types = null, string? preservation = null, Dictionary<string, long>? bytes = null)
    {
        if (LinuxEvidenceFileStamp.Read(path) is not string stamp) return null;
        var proof = new MeasuredExportProof(contract, stamp, sha256, new FileInfo(path).Length,
            footprint?.ExcludedComponentBytes, footprint?.NonComponentTensorPayloadBytes, "", types, preservation, bytes);
        return proof with { Digest = proof.Checksum() };
    }

    internal static async Task<MeasuredExportProof?> ReadAsync(string receipt, string path, string contract, CancellationToken ct)
    {
        if (!File.Exists(receipt) || !File.Exists(path)) return null;
        try
        {
            var proof = JsonSerializer.Deserialize<MeasuredExportProof>(await File.ReadAllTextAsync(receipt, ct));
            return proof is { Bytes: > 0, ArtifactSha256.Length: 64 } && proof.Contract == contract &&
                proof.ArtifactSha256.All(Uri.IsHexDigit) && proof.Digest == proof.Checksum() &&
                proof.Stamp != null && proof.Stamp == LinuxEvidenceFileStamp.Read(path) &&
                proof.Bytes == new FileInfo(path).Length ? proof : null;
        }
        catch (JsonException) { return null; }
        catch (FileNotFoundException) { return null; }
    }
}
