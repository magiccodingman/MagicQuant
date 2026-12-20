using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PinnedGgufDonorTests
{
    [Fact]
    public void Ordered_split_maps_preserve_metadata_and_only_shard_local_offsets()
    {
        var first = Shard(0, "a", "lfm3");
        var second = Shard(1, "b");
        var combined = PinnedGgufDonor.Combine([first, second]);
        Assert.Equal("lfm3", combined.Metadata.Architecture);
        Assert.Equal(["a", "b"], combined.Metadata.TensorNames);
        Assert.Equal("Q8_0", combined.Metadata.TensorTypes["b"]);
        Assert.Empty(combined.Metadata.TensorPayloadOffsets);
        Assert.Equal(64, combined.Shards[1].Metadata.TensorPayloadOffsets["b"]);
        Assert.Equal(256, combined.BytesFetched);
    }

    [Fact]
    public void Rejects_incomplete_sets_duplicate_names_and_conflicting_declarations()
    {
        var first = Shard(0, "a", "lfm3");
        Assert.Throws<InvalidDataException>(() => PinnedGgufDonor.Combine([first]));
        Assert.Throws<InvalidDataException>(() => PinnedGgufDonor.Combine([first, Shard(1, "a")]));
        Assert.Throws<InvalidDataException>(() => PinnedGgufDonor.Combine([first, Shard(0, "b")]));
        Assert.Throws<InvalidDataException>(() => PinnedGgufDonor.Combine([first, Shard(1, "b", "other")]));
        var second = Shard(1, "b");
        second.Metadata.SplitTensorCount = 3;
        Assert.Throws<InvalidDataException>(() => PinnedGgufDonor.Combine([first, second]));
    }

    private static PinnedGgufDirectory Shard(int index, string name, string? architecture = null) =>
        new(new(new Uri($"https://huggingface.co/test/split-{index}.gguf"), new string('a', 40), 1024, new string('b', 64)),
            128, new string('c', 64), new()
            {
                Architecture = architecture,
                SplitIndex = index,
                SplitCount = 2,
                SplitTensorCount = 2,
                TensorNames = [name],
                TensorTypes = new() { [name] = "Q8_0" },
                TensorShapes = new() { [name] = "32" },
                TensorPayloadOffsets = new() { [name] = 64 },
            });
}
