using System.Text.Json;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class HistoricalRecoveryTests
{
    [Fact]
    public void Missing_decision_requires_pinned_truth_live_plans_and_exact_learning_except_for_duplicates()
    {
        var pinned = new Dictionary<string, string> { ["x"] = "BF16" };
        var learned = new Dictionary<string, string> { ["x"] = "Q8_0" };
        var decision = new SourceRelativeRecipePolicy.Decision("x", new("Q8_0", 8, 8), false, "encoded");
        var plans = new QuantizationService.SourceRelativeExternalRecipePlans([decision], [decision], "a", "b");
        string Snapshot(QuantizationService.SourceRelativeExternalRecipePlans p) => JsonSerializer.Serialize(new
        {
            ProviderTensorTypes = pinned, NormalizedTensorTypes = learned, SourceRelativePlans = p
        });
        string json = Snapshot(plans);
        Assert.False(HistoricalProviderDecision.Resolve(json, pinned, plans, true, learned));
        Assert.Null(HistoricalProviderDecision.Resolve(json, learned, plans, true, learned));
        Assert.Null(HistoricalProviderDecision.Resolve(json, pinned, plans, true, null));
        Assert.Null(HistoricalProviderDecision.Resolve(json, pinned, plans, true, pinned));
        Assert.Null(HistoricalProviderDecision.Resolve("{", pinned, plans, true, learned));
        var duplicate = plans with { CompetitiveConstructionIdentity = "a" };
        Assert.Null(HistoricalProviderDecision.Resolve(json, pinned, duplicate, true, learned));
        Assert.True(HistoricalProviderDecision.Resolve(Snapshot(duplicate), pinned, duplicate, true, null));
        Assert.Null(HistoricalProviderDecision.Resolve(Snapshot(duplicate), pinned, duplicate, false, null));
    }

    [Fact]
    public void Mtp_migration_is_directional_and_limited_to_recorded_trunk_observations()
    {
        var migration = new MtpSourceMigration("old", "new", "runtime", ["seen"]);
        var observation = new MQ.DB.Models.BenchmarkEvidenceManifest
        {
            NativeSourceSha256 = "old", EvaluatorHash = "runtime", IdentityHash = "seen"
        };
        Assert.True(migration.Covers(observation, "runtime"));
        Assert.False(migration.Covers(observation, "another"));
        observation.IdentityHash = "unseen";
        Assert.False(migration.Covers(observation, "runtime"));
        var trunk = new TensorRecipeEntry("blk.4.x", "old", "BF16", "4", 8, "a");
        var mtp = trunk with { TensorName = "blk.40.x" };
        var previous = new TensorRecipe("one", "old", "directory", [trunk, mtp]);
        var next = new TensorRecipe("two", "new", "directory",
            [trunk with { BackingSourceSha256 = "new" }, mtp with { PayloadSha256 = "b" }]);
        Assert.True(migration.SameEvaluatedPayloads(previous, next));
        Assert.False(migration.SameEvaluatedPayloads(next, previous));
        Assert.False(migration.SameEvaluatedPayloads(previous, next with
            { Entries = [trunk with { PayloadSha256 = "x" }, mtp] }));
        Assert.False(migration.SameEvaluatedPayloads(previous, next with
            { Entries = [trunk, mtp with { Type = "Q8_0" }] }));
    }

    [Fact]
    public void Observation_recovers_exact_invocation_and_header_only()
    {
        string source = Guid.NewGuid().ToString();
        var invocation = new NativeConstructionInvocation("Q8_0", ["--example"], 8, "binary");
        var production = new ProductionGraphConstruction(source, "header", invocation);
        var recipe = new TensorRecipe(source + "1", source, "directory", [new("x", source, "Q8_0", "8", 18, "payload")]);
        var layout = new TensorRecipeLayout(96, 18, "header", 64, 32);
        HistoricalGraphPlans.Remember(production, recipe, layout);
        Assert.Equal(recipe.Sha256, HistoricalGraphPlans.Recipe(invocation.BindSource(source)));
        Assert.Null(HistoricalGraphPlans.Recipe(invocation.BindSource("another")));
        Assert.Null(HistoricalGraphPlans.Recipe((invocation with { Threads = 4 }).BindSource(source)));
        Assert.Equal(layout, HistoricalGraphPlans.Layout(recipe, "header"));
        Assert.Null(HistoricalGraphPlans.Layout(recipe, "wrong"));
        var other = recipe with { Sha256 = source + "2" };
        HistoricalGraphPlans.Remember(production, other, layout with { SerializedBytes = 95 });
        Assert.Null(HistoricalGraphPlans.Layout(other, "header"));
        Assert.Null(HistoricalGraphPlans.Recipe(invocation.BindSource(source)));
    }
}
