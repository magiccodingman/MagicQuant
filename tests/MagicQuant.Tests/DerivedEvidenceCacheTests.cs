using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public class DerivedEvidenceCacheTests
{
    [Fact]
    public async Task Pinned_siblings_share_one_fetch_failed_and_changed_proofs_miss()
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            int calls = 0;
            Task<PinnedGgufDirectory> Read(string revision, string file = "model.gguf") =>
                DerivedEvidenceCache.GetAtAsync(dir.FullName, "test", new { revision, file }, async () =>
                {
                    Interlocked.Increment(ref calls);
                    await Task.Yield();
                    return new PinnedGgufDirectory(new HuggingFacePinnedObject(
                        new Uri("https://example.com/model.gguf"), revision, 1234, new string('a', 64)),
                        100, new string('b', 64), new GgufTensorReadResult { SplitIndex = 0, TensorNames = ["a"] });
                }, default);
            var pair = await Task.WhenAll(Read("r1"), Read("r1"));
            Assert.Equal(1, calls);
            Assert.Equal(0, pair[1].Metadata.SplitIndex);
            Assert.Equal("a", Assert.Single(pair[1].Metadata.TensorNames));
            await File.WriteAllTextAsync(dir.GetFiles("*.json", SearchOption.AllDirectories).Single().FullName, "{");
            await Read("r1");
            await Read("r2");
            await Read("r2", "second.gguf");
            Assert.Equal(4, calls);
        }
        finally { dir.Delete(true); }
    }
}
