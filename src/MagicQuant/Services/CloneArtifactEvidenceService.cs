using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MagicQuant.Helpers;
using MQ.DB;

namespace MagicQuant.Services;

/// <summary>Build proof for clone artifacts. A matching file size or release summary
/// does not prove that the requested source, exact tensor recipe and imatrix were built.</summary>
public static class CloneArtifactEvidenceService
{
    public sealed record Proof(int SchemaVersion, string RequestHash, string ArtifactSha256, string? FileStamp = null, string? ReceiptHash = null);

    public static string ComputeRequestHash(string nativeSha256, string quantizerHash,
        string? imatrixSha256, string baseQuant, IReadOnlyDictionary<string, string> tensorTypes,
        bool allowMissingTensors, string? missingBaseQuant, int threadCount)
    {
        var input = new
        {
            SchemaVersion = 1, Native = nativeSha256, Quantizer = quantizerHash,
            Imatrix = imatrixSha256, BaseQuant = baseQuant.Trim().ToUpperInvariant(),
            AllowMissingTensors = allowMissingTensors,
            MissingBaseQuant = missingBaseQuant?.Trim().ToUpperInvariant(), ThreadCount = threadCount,
            Tensors = tensorTypes.OrderBy(x => x.Key, StringComparer.Ordinal)
                .Select(x => new { Name = x.Key, Type = x.Value.Trim().ToUpperInvariant() }).ToArray()
        };
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(JsonSerializer.Serialize(input)))).ToLowerInvariant();
    }

    public static async Task<string> CreateRequestHashAsync(IReadOnlyDictionary<string, string> tensorTypes,
        string baseQuant, bool allowMissingTensors, string? missingBaseQuant,
        CancellationToken ct = default)
    {
        var paths = new ModelArtifactPathService();
        var native = await BenchmarkEvidenceService.HashFileAsync(paths.GetNativeBaseGgufPath(), ct);
        var quantizer = await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct);
        var imatrix = Cache.IsImatrixAvailable
            ? await BenchmarkEvidenceService.HashFileAsync(Cache.ActiveImatrixPath
                ?? throw new InvalidOperationException("Active imatrix has no path."), ct)
            : null;
        string recipe = ComputeRequestHash(native, quantizer, imatrix, baseQuant, tensorTypes,
            allowMissingTensors, missingBaseQuant, Cache.SysInfo?.ThreadCount ?? Environment.ProcessorCount);
        var formats = Config.FreezeFormats;
        if (formats.Length != 0)
            recipe = BenchmarkEvidenceService.HashJson(new { Recipe = recipe, PreserveSourceFormats = formats });
        var names = Config.FreezeTensorNames;
        return names.Length == 0 ? recipe : BenchmarkEvidenceService.HashJson(new { Recipe = recipe, PreserveSourceTensorNames = names });
    }

    public static async Task<bool> CanReuseAsync(string outputPath, string proofPath,
        string requestHash, CancellationToken ct = default)
    {
        if (!File.Exists(outputPath) || !File.Exists(proofPath)) return false;
        try
        {
            var proof = JsonSerializer.Deserialize<Proof>(await File.ReadAllTextAsync(proofPath, ct));
            if (proof is not { SchemaVersion: 1 or 2 } || proof.RequestHash != requestHash) return false;
            if (proof.SchemaVersion == 2)
            {
                if (proof.ReceiptHash != BenchmarkEvidenceService.HashJson(proof with { ReceiptHash = null })) return false;
                if (proof.FileStamp != null && proof.FileStamp == LinuxEvidenceFileStamp.Read(outputPath)) return true;
            }
            return proof.ArtifactSha256 == await BenchmarkEvidenceService.HashGraphInputAsync(outputPath, ct);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return false;
        }
    }

    public static async Task WriteAsync(string outputPath, string proofPath, string requestHash,
        CancellationToken ct = default)
    {
        string? stamp = LinuxEvidenceFileStamp.Read(outputPath);
        var proof = new Proof(2, requestHash, await BenchmarkEvidenceService.HashGraphInputAsync(outputPath, ct), stamp);
        if (stamp != null && LinuxEvidenceFileStamp.Read(outputPath) != stamp)
            throw new IOException("Clone artifact changed during verification.");
        proof = proof with { ReceiptHash = BenchmarkEvidenceService.HashJson(proof) };
        Directory.CreateDirectory(Path.GetDirectoryName(proofPath)!);
        string temporary = proofPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            await File.WriteAllTextAsync(temporary, JsonSerializer.Serialize(proof), ct);
            File.Move(temporary, proofPath, overwrite: true);
        }
        finally { if (File.Exists(temporary)) File.Delete(temporary); }
    }
}
