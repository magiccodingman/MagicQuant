using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public class FrontierCurationTests
{
    private static Choice Row(string key, long trunk, long mtp, double loss) =>
        new(key, key, "MQ", "Q", false, false, trunk + mtp + 10, loss, 5, key, key,
            Trunk: trunk, Component: 0, Mtp: mtp);

    [Fact]
    public void RealDensePrefixCannotWalkToOneRepresentative()
    {
        ulong[] sizes = [
            11249586688, 11345793536, 11378725376, 11383804416, 11714269696, 11915596288,
            12302520832, 12388766208, 12393845248, 12429341184, 12890771968, 13522276864,
            13645976064, 14457180672, 14593921536, 15632216576, 15640015360, 15663739392,
            15793697280, 15846846976, 16077402624, 16248214016, 16272372224, 16351736320,
            16534057472, 16634327552, 16717165056, 17454838272, 17772491264, 17776554496,
            18857865728, 18862944768, 19863155200, 19878457856, 19879866880, 19903590912,
            20708438528, 20962718208, 22029513216, 22758494720, 22995866112, 23039775232,
            23059436032, 23533720064, 24466297344, 24490021376, 58933449216];
        Assert.All(sizes.Take(46).Zip(sizes.Skip(1).Take(45)), p => Assert.True(p.Second - p.First < 1430515876));
        var kept = FrontierCuration.Compact(sizes, x => x, .03);
        Assert.Equal(sizes[0], kept.First());
        Assert.Equal(sizes[^1], kept.Last());
        Assert.True(kept.Count < sizes.Length);
        Assert.All(sizes, x => Assert.Contains(kept, y => Math.Abs((double)y-x) <= .03*x));
        sizes[^1] *= 100;
        Assert.Equal(kept.SkipLast(1), FrontierCuration.Compact(sizes, x => x, .03).SkipLast(1));
    }

    [Fact]
    public void IndependentAxesTiesNativeAndOrder()
    {
        Choice[] rows = [Row("z",100,60,.2),Row("a",100,60,.2),Row("c",110,0,.3),
            Row("d",120,10,.1),Row("e",150,10,.1), Row("250:0:0:0:0:0:0:0:0:0",10,1,0)];
        foreach (var input in new[] {rows,rows.Reverse().ToArray()})
        {
            var trunk = FrontierCuration.Axis(input,"trunk");
            Assert.Equal(["a","d"], trunk.Select(x => x.Key));
            Assert.Equal(["c","d"], FrontierCuration.Axis(input,"main").Select(x => x.Key));
            Assert.Equal(120, SizeChoice.Bytes(rows[2], "main"));
            Assert.Equal(2, FrontierCuration.Defaults(trunk,"trunk",.99).Count);
        }
    }

    [Fact]
    public void ExplicitEditsSurviveBasisChangesAndBack()
    {
        var rows = new[] { Row("a",100,60,.2),Row("c",110,0,.3),Row("d",120,10,.1) };
        SavedRun run = new("test","s",null,null,null,5,[],[],[],rows,[],null,null,null,null);
        var review = new FrontierReview(run,.03);
        var keys = review.Prompt(new StringReader("1\nmain\nall\nready\n"),TextWriter.Null,"Model");
        Assert.Equal("c", Assert.Single(keys));
        Assert.Equal("a", Assert.Single(review.Prompt(new StringReader("trunk\nready\n"),TextWriter.Null,"Model")));
    }

    [Fact]
    public void SparseAndDisabledSpacingPreserveRows()
    {
        ulong[] sizes = [10, 50, 100, 500];
        Assert.Equal(sizes, FrontierCuration.Compact(sizes, x => x, .03));
        Assert.Equal(sizes, FrontierCuration.Compact(sizes, x => x, 0));
    }
}
