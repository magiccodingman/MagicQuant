using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class HuggingFacePinnedRangeReaderTests
{
    private static readonly string Revision = new('a', 40);
    private static readonly string ObjectHash = new('b', 64);
    private static readonly byte[] RangeBytes = [1, 5, 9];
    private static readonly string RangeHash = Convert.ToHexStringLower(SHA256.HashData(RangeBytes));

    [Fact]
    public async Task Resolves_a_commit_and_streams_only_the_verified_interval()
    {
        using var metadata = new HttpClient(new Handler(Head));
        using var ranges = new HttpClient(new Handler(request =>
        {
            Assert.Equal("bytes=2-4", request.Headers.Range?.ToString());
            Assert.Equal("identity", request.Headers.AcceptEncoding.Single().Value);
            return Range(HttpStatusCode.PartialContent, 2, 4, 10, RangeBytes);
        }));
        var reader = new HuggingFacePinnedRangeReader(metadata, ranges);
        var pinned = await reader.ResolveAsync("Owner/Model", Revision, "nested/space name.gguf", ObjectHash, 10);
        Assert.Equal($"/Owner/Model/resolve/{Revision}/nested/space%20name.gguf", pinned.Uri.AbsolutePath);
        await using var output = new MemoryStream();
        await reader.CopyVerifiedRangeAsync(pinned, 2, 3, RangeHash, output);
        Assert.Equal(RangeBytes, output.ToArray());
    }

    [Theory]
    [InlineData(200, 2, 4, 10)]
    [InlineData(206, 1, 3, 10)]
    [InlineData(206, 2, 4, 11)]
    public async Task Refuses_nonmatching_server_ranges_before_writing(int status, long first, long last, long size)
    {
        using var metadata = new HttpClient(new Handler(Head));
        using var ranges = new HttpClient(new Handler(_ => Range((HttpStatusCode)status, first, last, size, RangeBytes)));
        var reader = new HuggingFacePinnedRangeReader(metadata, ranges);
        var pinned = await reader.ResolveAsync("Owner/Model", Revision, "weights.gguf", ObjectHash, 10);
        await using var output = new MemoryStream();
        await Assert.ThrowsAsync<InvalidDataException>(() => reader.CopyVerifiedRangeAsync(pinned, 2, 3, RangeHash, output));
        Assert.Equal(0, output.Length);
    }

    [Fact]
    public async Task Rejects_changed_object_identity_and_different_range_bytes()
    {
        using var metadata = new HttpClient(new Handler(Head));
        using var ranges = new HttpClient(new Handler(_ => Range(HttpStatusCode.PartialContent, 2, 4, 10, [1, 2, 3])));
        var reader = new HuggingFacePinnedRangeReader(metadata, ranges);
        await Assert.ThrowsAsync<ArgumentException>(() => reader.ResolveAsync("Owner/Model", "main", "w.gguf", ObjectHash, 10));
        await Assert.ThrowsAsync<InvalidDataException>(() => reader.ResolveAsync("Owner/Model", Revision, "w.gguf", new string('c', 64), 10));
        var pinned = await reader.ResolveAsync("Owner/Model", Revision, "w.gguf", ObjectHash, 10);
        await Assert.ThrowsAsync<InvalidDataException>(() => reader.CopyVerifiedRangeAsync(pinned, 2, 3, RangeHash, Stream.Null));
    }

    private static HttpResponseMessage Head(HttpRequestMessage request)
    {
        Assert.Equal(HttpMethod.Head, request.Method);
        var response = new HttpResponseMessage(HttpStatusCode.Found);
        response.Headers.Add("x-repo-commit", Revision);
        response.Headers.Add("x-linked-etag", $"\"{ObjectHash}\"");
        response.Headers.Add("x-linked-size", "10");
        return response;
    }

    private static HttpResponseMessage Range(HttpStatusCode status, long start, long end, long length, byte[] payload)
    {
        var response = new HttpResponseMessage(status) { Content = new ByteArrayContent(payload) };
        response.Content.Headers.ContentRange = new ContentRangeHeaderValue(start, end, length);
        return response;
    }

    private sealed class Handler(Func<HttpRequestMessage, HttpResponseMessage> send) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var response = send(request);
            response.RequestMessage = request;
            return Task.FromResult(response);
        }
    }
}
