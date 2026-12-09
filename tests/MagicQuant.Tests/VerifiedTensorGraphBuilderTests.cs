using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class VerifiedTensorGraphBuilderTests
{
    [Fact]
    public void Graph_route_is_limited_to_the_known_exact_scope()
    {
        const string name = "blk.0.ffn_down.weight";
        IndexedTensor[] source = [new(name, "BF16", "7680,2048", 32, 40, "digest"),
            new("rest", "F32", "4", 128, 16, "digest")];
        var plan = new Dictionary<string, string> { [name] = "Q8_0", ["rest"] = "F32" };
        var empty = new HashSet<string>();

        Assert.Equal(name, Assert.Single(VerifiedTensorGraphBuilder.EligibleChanges("lfm3", source, plan, empty)!).Name);
        Assert.Null(VerifiedTensorGraphBuilder.EligibleChanges("qwen4exp", source, plan, empty));
        Assert.Null(VerifiedTensorGraphBuilder.EligibleChanges("lfm3", source, plan, new HashSet<string> { name }));
        plan["rest"] = "BF16";
        Assert.Null(VerifiedTensorGraphBuilder.EligibleChanges("lfm3", source, plan, empty));
    }
}
