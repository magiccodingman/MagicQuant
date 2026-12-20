using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;

namespace MagicQuant.Helpers;

internal sealed record LlamaRuntimeManifest(string Revision, string PatchSha256)
{
    internal const string Managed = "managed";
    internal const string PinnedVanilla = "pinned-vanilla";
    internal const string LatestVanilla = "latest-vanilla";
    internal const string ReceiptName = "magicquant-runtime.json";

    internal static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web) { WriteIndented = true };
    private static readonly Assembly Assembly = typeof(LlamaRuntimeManifest).Assembly;
    private const string ResourcePrefix = "MagicQuant.NativeRuntime.";
    private static readonly string[] ManagedPatches =
        ["imatrix-durable.patch", "llama-selected-fresh.patch", "llama-graph-native-header.patch"];

    internal static string NormalizeMode(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        null or Managed => Managed,
        PinnedVanilla => PinnedVanilla,
        LatestVanilla => LatestVanilla,
        _ => throw new ArgumentException("llama runtime must be managed, pinned-vanilla, or latest-vanilla.")
    };

    internal static bool IsRevision(string? value) => value?.Length == 40 && value.All(Uri.IsHexDigit);

    internal static LlamaRuntimeManifest Read()
    {
        using Stream stream = OpenResource("manifest.json");
        var manifest = JsonSerializer.Deserialize<LlamaRuntimeManifest>(stream, JsonOptions);
        if (manifest is null || !IsRevision(manifest.Revision) ||
            !string.Equals(Convert.ToHexStringLower(SHA256.HashData(ReadManagedPatch())), manifest.PatchSha256, StringComparison.Ordinal))
            throw new InvalidDataException("The embedded llama.cpp patch manifest is invalid.");
        return manifest;
    }

    internal static byte[] ReadManagedPatch()
    {
        using var output = new MemoryStream();
        foreach (string name in ManagedPatches)
        {
            using var patch = OpenResource(name);
            patch.CopyTo(output);
        }
        return output.ToArray();
    }

    internal static Stream OpenResource(string filename) =>
        Assembly.GetManifestResourceStream(ResourcePrefix + filename) ??
        throw new InvalidDataException($"Missing native runtime resource {filename}.");

    internal static string HashFile(string path) => Hash(File.OpenRead(path));

    private static string Hash(Stream stream)
    {
        using (stream) return Convert.ToHexStringLower(SHA256.HashData(stream));
    }
}

internal sealed record LlamaRuntimeReceipt(string Mode, string Revision, string? PatchSha256,
    IReadOnlyList<string> BuildArguments, IReadOnlyDictionary<string, string> Toolchain,
    IReadOnlyDictionary<string, string> BinarySha256);
