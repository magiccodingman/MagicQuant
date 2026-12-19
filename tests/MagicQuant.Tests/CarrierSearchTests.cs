using MagicQuant.Services;
using MagicQuant.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class CarrierSearchTests
{
    [Theory]
    [InlineData("27", 67954476192L, 0.029274, "26.993558687")]
    [InlineData("17", 57753666208L, 0.115553, "16.792748703")]
    public void Cap_uses_exact_bytes_and_can_surface_omitted_recipes(string cap, long bytes, double kld, string smaller)
    {
        var item = PublicationTests.Example("fixture").Rows[2] with { Bytes = bytes, Kld = kld, Component = 40960917504 };
        var full = item with { Key = "other", Bytes = bytes - 100, Kld = kld + 0.01 };
        var tooBig = item with { Key = "larger", Bytes = long.Parse(cap) * 1_000_000_000 + 40960917505, Kld = 0 };
        Assert.Equal(item, SizeChoice.Best([tooBig, full, item], "main", cap));
        Assert.Equal(full, SizeChoice.Best([item, full], "main", smaller));
        Assert.Null(SizeChoice.Best([item], "total", cap));
    }

    private static CarrierSearch.Point Example(string id, double kld)
    {
        var entries = Enumerable.Range(0, 10).SelectMany(n => new[] { "ffn_up_exps", "ffn_gate_exps", "ffn_down_exps", "residual" }
            .Select(role => new TensorRecipeEntry($"blk.{n}.{role}.weight", id, "Q4_K", "256", 144, SelectionArchive.Hash(role + id + n)))).ToArray();
        var recipe = new TensorRecipe(TensorInventoryStore.IdentifyRecipe("d", entries), "primary", "d", entries);
        return new(new BenchmarkSnapshotRecord { Kld = kld }, recipe, 1000, 20, id);
    }

    [Fact]
    public void Cross_provider_pair_keeps_residuals_and_joint_late_layers()
    {
        var p = Example("p", 0.05); var u = Example("u", 0.04); var d = Example("d", 0.03);
        var late = CarrierSearch.Late(Enumerable.Range(0, 40).Where(i => i % 4 < 2).ToArray(), p.Map);
        Assert.Equal([32, 33, 36, 37], late);
        var up = new CarrierSearch.Patch("up", u, late, 0, 0, 0);
        var down = new CarrierSearch.Patch("down", d, [2, 6], 0, 0, 0);
        var map = CarrierSearch.Edit(p.Map, up, down);
        Assert.Equal(u.Map.Entries[33], map.Entries[33]);
        Assert.Equal(d.Map.Entries[6], map.Entries[6]);
        Assert.Equal(p.Map.Entries[3], map.Entries[3]);
        Assert.Equal(p.Map.Entries[1], map.Entries[1]);
        Assert.Throws<InvalidDataException>(() => CarrierSearch.Edit(p.Map, up, up));
        Assert.Equal("ple", CarrierSearch.Group("blk.1.ple_value.weight"));
        Assert.Equal("routed-down", CarrierSearch.Group("blk.2.ffn_down_exps.weight"));
        var matched = new CarrierSearch.Point(new BenchmarkSnapshotRecord { Kld = 0.042 }, CarrierSearch.Edit(p.Map, up), 1000, 20, "x");
        var forecast = CarrierSearch.Forecast(p, u, late, [p, u, matched], 0);
        Assert.Equal(1, forecast.Count);
        Assert.Equal(-0.008, forecast.Loss, 8);
    }

    [Fact]
    public void Reuse_checks_numerical_route_and_never_matches_a_new_map()
    {
        var p = Example("x", 0.04);
        var c = new TensorGraphEvaluationContract(p.Map.Sha256, TensorGraphEvaluationRoute.FreshSelected, "r", "c", "p", "t", "s", "gpu", 20);
        CarrierReceipts.Bind([new("test", c, null!, p.Map, "parent", "fixture")]);
        try
        {
            Assert.True(CarrierReceipts.TryGet(c, out _));
            Assert.False(CarrierReceipts.TryGet(c with { RecipeSha256 = "other" }, out _));
            Assert.Throws<InvalidDataException>(() => CarrierReceipts.TryGet(c with { ActualOffloadLayers = 19 }, out _));
            Assert.Throws<InvalidDataException>(() => CarrierReceipts.TryGet(c with { CorpusSha256 = "wrong" }, out _));
        }
        finally { CarrierReceipts.Clear(); }
    }
}
