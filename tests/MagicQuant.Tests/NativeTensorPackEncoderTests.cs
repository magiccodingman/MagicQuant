using System.Security.Cryptography;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class NativeTensorPackEncoderTests
{
    [Fact]
    public async Task Encoding_reuses_a_verified_alias_but_refuses_corruption_without_one()
    {
        var work = Directory.CreateTempSubdirectory("mq-pack-alias-");
        try
        {
            string good = Path.Combine(work.FullName, "good.gguf");
            string corrupt = Path.Combine(work.FullName, "corrupt.gguf");
            byte[] tensor = [2, 3, 4];
            await File.WriteAllBytesAsync(good, [1, .. tensor]);
            await File.WriteAllBytesAsync(corrupt, [1, 4, 3, 2]);
            var indexed = new IndexedTensor("weight", "Q8_0", "fixture", 1, tensor.Length,
                Convert.ToHexStringLower(SHA256.HashData(tensor)));
            TensorInventoryLocation Location(string path) =>
                new(path, 4, File.GetLastWriteTimeUtc(path), "receipt", "revision", indexed);
            var expected = Location(good);
            var bad = Location(corrupt);
            Assert.Equal(expected, await NativeTensorPackEncoder.FindVerifiedEncodingAsync([bad, expected], default));
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                NativeTensorPackEncoder.FindVerifiedEncodingAsync([bad], default));
            File.Delete(corrupt);
            Assert.Null(await NativeTensorPackEncoder.FindVerifiedEncodingAsync([bad], default));
        }
        finally
        {
            work.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task Interrupted_publication_adopts_only_a_byte_identical_reproduction()
    {
        var work = Directory.CreateTempSubdirectory("mq-pack-recovery-");
        try
        {
            string destination = Path.Combine(work.FullName, "published.gguf");
            string staging = Path.Combine(work.FullName, "reproduced.gguf");
            byte[] contents = [1, 2, 3, 4];
            await File.WriteAllBytesAsync(destination, contents);
            await File.WriteAllBytesAsync(staging, contents);
            var fresh = new IndexedTensorSource(staging, contents.Length, File.GetLastWriteTimeUtc(staging),
                Convert.ToHexStringLower(SHA256.HashData(contents)), "header", []);

            var recovered = await NativeTensorPackEncoder.PublishVerifiedOutputAsync(fresh, destination, default);
            Assert.Equal(destination, recovered.Path);
            Assert.Equal(contents, await File.ReadAllBytesAsync(destination));

            byte[] conflict = [4, 3, 2, 1];
            await File.WriteAllBytesAsync(destination, conflict);
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                NativeTensorPackEncoder.PublishVerifiedOutputAsync(fresh, destination, default));
            Assert.Equal(conflict, await File.ReadAllBytesAsync(destination));
        }
        finally
        {
            work.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task Distinct_encoding_contracts_share_one_exact_generated_pack()
    {
        var work = Directory.CreateTempSubdirectory("mq-encoded-content-");
        try
        {
            async Task<IndexedTensorSource> Stage(string name, string type, byte[] bytes)
            {
                string path = Path.Combine(work.FullName, name);
                await File.WriteAllBytesAsync(path, bytes);
                return new(path, bytes.Length, File.GetLastWriteTimeUtc(path),
                    Convert.ToHexStringLower(SHA256.HashData(bytes)),
                    Convert.ToHexStringLower(SHA256.HashData(bytes[..1])),
                    [new("weight", type, "32,1", 1, bytes.Length - 1,
                        Convert.ToHexStringLower(SHA256.HashData(bytes[1..])))]);
            }

            var store = new TensorInventoryStore(Path.Combine(work.FullName, "inventory.sqlite"), pooling: false);
            var native = await Stage("native.gguf", "BF16", [1, 8, 8]);
            store.RegisterSource(native, "fixture-native");
            var request = NativeTensorPackEncoder.CreateRequest(native, "fixture-native", native.Tensors.Single(),
                "Q8_0", new string('b', 64), matrixSha256: null, threads: 1);
            var alternative = NativeTensorPackEncoder.CreateRequest(native, "fixture-native", native.Tensors.Single(),
                "Q8_0", new string('b', 64), matrixSha256: null, threads: 2);
            var encoder = new NativeTensorPackEncoder(new MagicQuant.Helpers.PythonManager(work.FullName), store);
            var first = await Stage("first.stage", "Q8_0", [1, 2, 3]);
            var second = await Stage("second.stage", "Q8_0", [1, 2, 3]);
            string firstDestination = Path.Combine(work.FullName, "first.gguf");
            string secondDestination = Path.Combine(work.FullName, "second.gguf");

            var firstLocation = await encoder.RetainVerifiedOutputAsync(first, firstDestination, request, default);
            var secondLocation = await encoder.RetainVerifiedOutputAsync(second, secondDestination, alternative, default);

            Assert.Equal(firstLocation.Path, secondLocation.Path);
            Assert.False(File.Exists(secondDestination));
            Assert.Equal(firstDestination, Assert.Single(store.FindEncoding(request).Select(item => item.Path).Distinct()));
            Assert.Equal(firstDestination, Assert.Single(store.FindEncoding(alternative).Select(item => item.Path).Distinct()));
        }
        finally
        {
            work.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("BF16", "7680,2048", "Q8_0", true)]
    [InlineData("BF16", "7680,2048", "Q6_K", true)]
    [InlineData("BF16", "4,8192", "Q8_0", false)]
    [InlineData("BF16", "4096,2048,256", "Q8_0", false)]
    [InlineData("F32", "7680,2048", "Q8_0", false)]
    [InlineData("BF16", "7680,2048", "IQ1_S", false)]
    public void Geometry_gate_preserves_conventional_encoding_for_unqualified_inputs(
        string type, string shape, string target, bool eligible)
    {
        var tensor = new IndexedTensor("weight", type, shape, 64, 1024, "fixture");
        if (eligible)
            NativeTensorPackEncoder.ValidateGeometry(tensor, target, 4);
        else
            Assert.Throws<InvalidDataException>(() => NativeTensorPackEncoder.ValidateGeometry(tensor, target, 4));
    }
}
