using System.Security.Cryptography;
using System.Text.Json;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class QualifiedComponentPayloadTests
{
    [Fact]
    public async Task Insertion_changes_only_the_verified_tensor_region()
    {
        using var files = new TestFiles();
        await files.InsertAsync();
        Assert.Equal(new byte[] { 7, 2, 3, 7 }, await File.ReadAllBytesAsync(files.Staging));
    }

    [Fact]
    public async Task Identical_tensor_shape_does_not_allow_cross_checkpoint_reuse()
    {
        using var files = new TestFiles();
        await Assert.ThrowsAsync<InvalidDataException>(() => files.InsertAsync(new string('b', 64)));
        Assert.Equal(new byte[] { 7, 7, 7, 7 }, await File.ReadAllBytesAsync(files.Staging));
    }

    [Fact]
    public async Task Source_immutable_tensor_cannot_be_replaced()
    {
        using var files = new TestFiles();
        files.Authoritative.ProtectedTensors.Add("table", files.Selection.Tensors["table"]);
        await Assert.ThrowsAsync<InvalidDataException>(() => files.InsertAsync());
        Assert.Equal(new byte[] { 7, 7, 7, 7 }, await File.ReadAllBytesAsync(files.Staging));
    }

    private sealed class TestFiles : IDisposable
    {
        private readonly string _directory = Directory.CreateTempSubdirectory().FullName;
        private static readonly string SourceHash = new('a', 64);
        private string Component => Path.Combine(_directory, "component");
        public string Staging => Path.Combine(_directory, "staging");
        public GgufTensorReadResult Authoritative { get; } = new() { TensorShapes = new() { ["table"] = "128,2" } };
        public QualifiedComponentPayload Selection { get; }

        public TestFiles()
        {
            File.WriteAllBytes(Component, [9, 2, 3, 9]);
            File.WriteAllBytes(Staging, [7, 7, 7, 7]);
            var tensor = new ProtectedTensor("Q8_0", "128,2", 2, Convert.ToHexString(SHA256.HashData(new byte[] { 2, 3 })));
            Selection = new QualifiedComponentPayload(SourceHash,
                new Dictionary<string, ProtectedTensor> { ["table"] = tensor }, JsonSerializer.SerializeToElement(new { }));
        }

        public Task InsertAsync(string? sourceHash = null)
        {
            var metadata = new GgufTensorReadResult
            {
                ProtectedTensors = new(Selection.Tensors),
                ProtectedOptions = Selection.TensorOptions,
                TensorPayloadOffsets = new() { ["table"] = 1 },
                TensorPayloadBytes = new() { ["table"] = 2 }
            };
            return QualifiedComponentPayloadService.InsertAsync(Component, metadata, Staging, metadata,
                Authoritative, sourceHash ?? SourceHash, Selection, CancellationToken.None);
        }

        public void Dispose() => Directory.Delete(_directory, recursive: true);
    }
}
