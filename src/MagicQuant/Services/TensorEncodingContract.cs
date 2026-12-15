using System.Security.Cryptography;
using System.Text.Json;

namespace MagicQuant.Services;

internal sealed record TensorEncodingDependency(string TensorName, string PayloadSha256);

internal sealed record TensorEncodingContract(
    string SourceSha256,
    string SourceRevision,
    string TensorName,
    string SourcePayloadSha256,
    string TargetType,
    string EncoderSha256,
    string OptionsSha256,
    string? ImatrixSha256,
    IReadOnlyList<TensorEncodingDependency> Dependencies)
{
    public (string Sha256, string CanonicalJson) Identify()
    {
        Text(SourceRevision, nameof(SourceRevision));
        Text(TensorName, nameof(TensorName));
        Text(TargetType, nameof(TargetType));
        var dependencies = Dependencies.OrderBy(d => d.TensorName, StringComparer.Ordinal).ToArray();
        if (dependencies.Select(d => d.TensorName).Distinct(StringComparer.Ordinal).Count() != dependencies.Length)
            throw new ArgumentException("Coupled tensor names must be unique.", nameof(Dependencies));
        var canonical = JsonSerializer.SerializeToUtf8Bytes(new
        {
            Version = 1,
            SourceSha256 = Digest(SourceSha256),
            SourceRevision,
            TensorName,
            SourcePayloadSha256 = Digest(SourcePayloadSha256),
            TargetType = TargetType.ToUpperInvariant(),
            EncoderSha256 = Digest(EncoderSha256),
            OptionsSha256 = Digest(OptionsSha256),
            ImatrixSha256 = ImatrixSha256 is null ? null : Digest(ImatrixSha256),
            Dependencies = dependencies.Select(d => new
            {
                TensorName = Text(d.TensorName, nameof(Dependencies)),
                PayloadSha256 = Digest(d.PayloadSha256),
            }),
        });
        return (Convert.ToHexStringLower(SHA256.HashData(canonical)), System.Text.Encoding.UTF8.GetString(canonical));
    }

    private static string Text(string value, string field) =>
        !string.IsNullOrWhiteSpace(value) ? value : throw new ArgumentException("Empty encoding contract field.", field);

    private static string Digest(string value) =>
        value is { Length: 64 } && value.All(Uri.IsHexDigit)
            ? value.ToLowerInvariant()
            : throw new ArgumentException("An encoding contract digest must be a complete SHA-256.");
}
