using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class HuggingFaceGgufDirectoryReaderTests
{
    [Fact]
    public void Unfetched_sparse_metadata_does_not_count_as_a_complete_prefix()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(0x46554747U);
            writer.Write(3U);
            writer.Write(1UL);
            writer.Write(1UL);
            writer.Write(4UL);
            writer.Write("test"u8);
            writer.Write(9U);
            writer.Write(8U);
            writer.Write(1UL);
            writer.Write(3UL);
            writer.Write("abc"u8);
            writer.Write(1UL);
            writer.Write("w"u8);
            writer.Write(1U);
            writer.Write(8UL);
            writer.Write(0U);
            writer.Write(0UL);
        }
        long boundary = stream.Length;
        stream.SetLength(4096);
        stream.Position = 0;
        Assert.False(GgufDirectoryBoundary.IsComplete(stream, boundary - 1));
        stream.Position = 0;
        Assert.True(GgufDirectoryBoundary.IsComplete(stream, boundary));
    }

    [Theory]
    [InlineData(48, 32, 92, 16, 47, 0)]
    [InlineData(48, 64, 92, 16, 100, 0)]
    [InlineData(48, 32, 92, 40, 100, 0)]
    [InlineData(48, 32, 92, 16, 48, 48)]
    public void Directory_needs_only_fetched_metadata_and_valid_nonoverlapping_tensor_extents(
        long offset, long length, long secondOffset, long secondLength, long fetched, long expected)
    {
        var metadata = new GgufTensorReadResult
        {
            Architecture = "gguf-test",
            TensorNames = ["a", "b"],
            TensorTypes = new() { ["a"] = "F32", ["b"] = "F32" },
            TensorShapes = new() { ["a"] = "4", ["b"] = "4" },
            TensorPayloadOffsets = new() { ["a"] = offset, ["b"] = secondOffset },
            TensorPayloadBytes = new() { ["a"] = length, ["b"] = secondLength },
        };
        Assert.Equal(expected, HuggingFaceGgufDirectoryReader.ValidateDirectory(metadata, 128, fetched));
    }
}
