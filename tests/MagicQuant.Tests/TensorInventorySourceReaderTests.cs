using MagicQuant.Services;
using System.Security.Cryptography;
using Xunit;

namespace MagicQuant.Tests;

public sealed class TensorInventorySourceReaderTests
{
    [Fact]
    public void Indexed_protected_binding_checks_geometry_and_payload_offsets()
    {
        const string name = "per_layer_token_embd.weight";
        string digest = new('a', 64);
        var source = new IndexedTensorSource("indexed.gguf", 256, DateTime.UnixEpoch, digest, digest,
            [new(name, "BF16", "8,8", 128, 128, digest)]);
        var metadata = new GgufTensorReadResult
        {
            ProtectedTensors = new() { [name] = new("BF16", "8,8", 128, "") },
            TensorPayloadOffsets = new() { [name] = 128 },
        };

        GgufMetadataReader.BindIndexedProtectedPayloads(metadata, source);
        Assert.Equal(digest, metadata.ProtectedTensors[name].Sha256);

        metadata.TensorPayloadOffsets[name] = 120;
        Assert.Throws<InvalidDataException>(() => GgufMetadataReader.BindIndexedProtectedPayloads(metadata, source));
    }

    [Fact]
    public async Task Indexes_payloads_in_file_order_without_copying_padding_into_payload_hashes()
    {
        byte[] bytes = [71, 71, 85, 70, 5, 6, 0, 8, 9, 0];
        string path = Path.GetTempFileName();
        try
        {
            await File.WriteAllBytesAsync(path, bytes);
            IndexedTensorSource index = await TensorInventorySourceReader.ReadAsync(path, Directory());
            Assert.Equal(Hash(bytes), index.Sha256);
            Assert.Equal(Hash(bytes[..4]), index.DirectorySha256);
            Assert.Collection(index.Tensors,
                tensor => Assert.Equal(new IndexedTensor("first", "BF16", "1", 4, 2, Hash(bytes[4..6])), tensor),
                tensor => Assert.Equal(new IndexedTensor("second", "BF16", "1", 7, 2, Hash(bytes[7..9])), tensor));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task Indexes_the_resolved_payload_file_through_a_symbolic_alias()
    {
        if (!OperatingSystem.IsLinux())
            return;

        string root = System.IO.Directory.CreateTempSubdirectory().FullName;
        try
        {
            byte[] bytes = [71, 71, 85, 70, 5, 6, 0, 8, 9, 0];
            string path = Path.Combine(root, "native.gguf");
            string alias = Path.Combine(root, "alias.gguf");
            await File.WriteAllBytesAsync(path, bytes);
            File.CreateSymbolicLink(alias, Path.GetFileName(path));

            var previous = Config.Current;
            try
            {
                var config = MagicQuant.Configuration.MagicQuantYamlConfig.CreateDefault();
                config.Source.GgufPath = alias;
                Config.Load(config);
                var paths = new ModelArtifactPathService();
                string nativePath = paths.GetNativeBaseGgufPath();
                Assert.Equal(path, nativePath);
                var conversion = new NativeModelConversionService(paths, new MagicQuant.Helpers.PythonManager(root));
                Assert.Equal(path, await conversion.EnsureAsync());
                Assert.Equal(bytes.Length, new FileInfo(nativePath).Length);
            }
            finally
            {
                Config.Load(previous);
            }

            var source = await TensorInventorySourceReader.ReadAsync(alias, Directory());
            Assert.Equal(path, source.Path);
            Assert.Equal(bytes.Length, source.Length);
            Assert.Equal(Hash(bytes), source.Sha256);
        }
        finally
        {
            System.IO.Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData(5, 2)]
    [InlineData(9, 2)]
    [InlineData(7, 0)]
    public async Task Refuses_invalid_or_overlapping_extents(long offset, long length)
    {
        string path = Path.GetTempFileName();
        try
        {
            await File.WriteAllBytesAsync(path, new byte[10]);
            var directory = Directory();
            directory.TensorPayloadOffsets["second"] = offset;
            directory.TensorPayloadBytes["second"] = length;
            await Assert.ThrowsAsync<InvalidDataException>(() => TensorInventorySourceReader.ReadAsync(path, directory));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static GgufTensorReadResult Directory() => new()
    {
        TensorNames = ["second", "first"],
        TensorTypes = new() { ["first"] = "BF16", ["second"] = "BF16" },
        TensorShapes = new() { ["first"] = "1", ["second"] = "1" },
        TensorPayloadOffsets = new() { ["first"] = 4, ["second"] = 7 },
        TensorPayloadBytes = new() { ["first"] = 2, ["second"] = 2 },
    };

    private static string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
}
