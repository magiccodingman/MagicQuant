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
