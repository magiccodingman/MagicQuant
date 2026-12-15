using System.Buffers;
using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;

namespace MagicQuant.Services;

internal sealed record HuggingFacePinnedObject(Uri Uri, string Revision, long Length, string ObjectSha256);

internal sealed class HuggingFacePinnedRangeReader(HttpClient metadataClient, HttpClient rangeClient)
{
    // The metadata client must expose the original Hugging Face response without following redirects.
    public async Task<HuggingFacePinnedObject> ResolveAsync(string repository, string revision, string file,
        string objectSha256, long length, CancellationToken ct = default)
    {
        if (objectSha256 is not { Length: 64 } || !objectSha256.All(Uri.IsHexDigit))
            throw new ArgumentException("Selective reading requires a pinned object SHA-256.", nameof(objectSha256));
        if (length <= 0)
            throw new ArgumentOutOfRangeException(nameof(length));
        var pinned = await ResolveProviderObjectAsync(repository, revision, file, ct);
        if (pinned.Length != length || !string.Equals(pinned.ObjectSha256, objectSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Hugging Face object identity differs from the expected receipt.");
        return pinned;
    }

    internal async Task<HuggingFacePinnedObject> ResolveProviderObjectAsync(string repository, string revision,
        string file, CancellationToken ct)
    {
        if (revision is not { Length: 40 } || !revision.All(Uri.IsHexDigit))
            throw new ArgumentException("Selective reading requires a pinned commit revision.", nameof(revision));
        string[] parts = repository.Split('/');
        if (parts.Length != 2)
            throw new ArgumentException("A namespace and repository name are required.", nameof(repository));
        var uri = new Uri($"https://huggingface.co/{EscapePath(parts)}/resolve/{revision.ToLowerInvariant()}/{EscapePath(file.Split('/'))}");

        using var request = new HttpRequestMessage(HttpMethod.Head, uri);
        using var response = await metadataClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
        string? objectSha256 = SingleHeader(response, "x-linked-etag")?.Trim('"');
        if (response.RequestMessage?.RequestUri != uri ||
            (int)response.StatusCode is < 200 or >= 400 ||
            !string.Equals(SingleHeader(response, "x-repo-commit"), revision, StringComparison.OrdinalIgnoreCase) ||
            objectSha256 is not { Length: 64 } || !objectSha256.All(Uri.IsHexDigit) ||
            !long.TryParse(SingleHeader(response, "x-linked-size"), NumberStyles.None, CultureInfo.InvariantCulture, out long observedSize) ||
            observedSize <= 0)
            throw new InvalidDataException("Hugging Face did not confirm the pinned object's identity and size.");
        return new(uri, revision.ToLowerInvariant(), observedSize, objectSha256.ToLowerInvariant());
    }

    public Task CopyVerifiedRangeAsync(HuggingFacePinnedObject source, long offset, long length,
        string expectedSha256, Stream staging, CancellationToken ct = default)
    {
        if (expectedSha256 is not { Length: 64 } || !expectedSha256.All(Uri.IsHexDigit))
            throw new ArgumentException("A trusted SHA-256 is required for exact payload import.", nameof(expectedSha256));
        return CopyRangeAsync(source, offset, length, expectedSha256, staging, ct);
    }

    // Directory bytes are pinned provider metadata; payload imports use the independently known digest.
    internal Task CopyDirectoryIntervalAsync(HuggingFacePinnedObject source, long offset, long length,
        Stream staging, CancellationToken ct) => CopyRangeAsync(source, offset, length, null, staging, ct);

    private async Task CopyRangeAsync(HuggingFacePinnedObject source, long offset, long length,
        string? expectedSha256, Stream staging, CancellationToken ct)
    {
        if (offset < 0 || offset >= source.Length || length <= 0 || length > source.Length - offset)
            throw new ArgumentOutOfRangeException(nameof(offset), "Range is outside the pinned object.");
        if (source.Uri.Scheme != Uri.UriSchemeHttps || source.Uri.Host != "huggingface.co")
            throw new ArgumentException("A Hugging Face pinned source URL is required.", nameof(source));

        long last = offset + length - 1;
        using var request = new HttpRequestMessage(HttpMethod.Get, source.Uri);
        request.Headers.Range = new RangeHeaderValue(offset, last);
        request.Headers.AcceptEncoding.ParseAdd("identity");
        using var response = await rangeClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
        var range = response.Content.Headers.ContentRange;
        if (response.StatusCode != HttpStatusCode.PartialContent ||
            response.RequestMessage?.RequestUri?.Scheme != Uri.UriSchemeHttps ||
            range?.Unit != "bytes" || range.From != offset || range.To != last || range.Length != source.Length ||
            (response.Content.Headers.ContentLength is long contentLength && contentLength != length) ||
            response.Content.Headers.ContentEncoding.Any(encoding => !encoding.Equals("identity", StringComparison.OrdinalIgnoreCase)))
            throw new InvalidDataException("Range response did not match the pinned byte interval.");

        await using var content = await response.Content.ReadAsStreamAsync(ct);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(1024 * 1024);
        try
        {
            for (long remaining = length; remaining > 0;)
            {
                int count = (int)Math.Min(buffer.Length, remaining);
                var slice = buffer.AsMemory(0, count);
                await content.ReadExactlyAsync(slice, ct);
                hash.AppendData(slice.Span);
                await staging.WriteAsync(slice, ct);
                remaining -= count;
            }
            if (await content.ReadAsync(buffer.AsMemory(0, 1), ct) != 0)
                throw new InvalidDataException("Range response exceeded the requested byte interval.");
            if (expectedSha256 is not null &&
                !string.Equals(Convert.ToHexStringLower(hash.GetHashAndReset()), expectedSha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Remote range bytes did not match the trusted payload SHA-256.");
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static string? SingleHeader(HttpResponseMessage response, string key) =>
        response.Headers.TryGetValues(key, out var values) && values.Take(2).ToArray() is [var value] ? value : null;

    private static string EscapePath(string[] parts)
    {
        if (parts.Length == 0 || parts.Any(part => string.IsNullOrWhiteSpace(part) || part is "." or ".." || part.Contains('\\')))
            throw new ArgumentException("Invalid Hugging Face path.");
        return string.Join('/', parts.Select(Uri.EscapeDataString));
    }
}
