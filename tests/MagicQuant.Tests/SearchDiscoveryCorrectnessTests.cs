using DuckDB.NET.Data;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Xunit;

namespace MagicQuant.Tests;

public sealed class SearchDiscoveryCorrectnessTests
{
    [Fact]
    public void Near_miss_shares_request_budget_and_compatible_reuse_remains_free()
    {
        var budget = new ConditionalDiscoveryBudget(1);
        Assert.True(budget.TryReserveNearMiss(hasCompatibleMeasurement: true));
        Assert.Equal(0, budget.NearMissRequests);
        Assert.True(budget.TryReserveNearMiss(hasCompatibleMeasurement: false));
        Assert.Equal(1, budget.NearMissRequests);
        Assert.False(budget.TryReserve(restoration: false));
        Assert.False(budget.TryReserve(restoration: true));
        Assert.False(budget.TryReserveNearMiss(hasCompatibleMeasurement: false));
        Assert.True(budget.TryReserveNearMiss(hasCompatibleMeasurement: true));

        var exhausted = new ConditionalDiscoveryBudget(0);
        Assert.False(exhausted.TryReserveNearMiss(hasCompatibleMeasurement: false));
        Assert.True(exhausted.TryReserveNearMiss(hasCompatibleMeasurement: true));
    }

    [Fact]
    public void Late_conditional_mechanisms_share_new_request_allowance()
    {
        var budget = new ConditionalDiscoveryBudget(2);
        Assert.True(budget.TryReserve(restoration: false));
        Assert.True(budget.TryReserve(restoration: true));
        Assert.False(budget.TryReserve(restoration: true));
        Assert.Equal(1, budget.RescueRequests);
        Assert.Equal(1, budget.RestorationRequests);
        Assert.False(new ConditionalDiscoveryBudget(0).TryReserve(restoration: false));
        Assert.True(new ConditionalDiscoveryBudget(null).TryReserve(restoration: true));
    }

    [Fact]
    public void Restoration_uses_measured_regional_donors_and_leaves_high_fidelity_only_frontier_idle()
    {
        static BenchmarkSnapshotRecord Snapshot(BaselineQuants baseline, ulong bytes, double kld)
        {
            var quant = HybridQuant.CreatePureBaseline(baseline);
            return new() { Quant = quant, Config = (TensorConfig)quant, SizeBytes = bytes, Kld = kld, Ppl = 8 };
        }

        var low = Snapshot(BaselineQuants.IQ3_S, 600_000_000, .17);
        var neighbor = Snapshot(BaselineQuants.Q4_K_M, 740_000_000, .08);
        var high = Snapshot(BaselineQuants.Q8_0, 1_400_000_000, .001);
        var groups = new[] { TReg.AttnKV, TReg.FfnDown };
        Assert.Null(AdaptiveRestorationPlanner.Select([high], groups));

        var region = Assert.IsType<RestorationRegion>(AdaptiveRestorationPlanner.Select([high, neighbor, low], groups));
        Assert.Same(low, region.Incumbent);
        Assert.Same(neighbor, region.Ceiling);
        Assert.Equal(2, region.Swaps.Count);
        var swap = region.Swaps[0];
        var quant = region.Apply(swap);
        Assert.Equal(BaselineQuants.IQ3_S.UniqueId, quant.BaseQuant.UniqueId);
        Assert.Equal(BaselineQuants.Q4_K_M.UniqueId, quant.GetRequiredTensor(swap.Group).CandidateBaseline!.UniqueId);
        Assert.Single(quant.Tensors);
    }

    [Fact]
    public void Undefined_damage_ratios_serialize_without_losing_raw_measurements()
    {
        var witness = new IsolationBadTradeRecord
        {
            AnchorPplDeltaPercent = 0,
            RemovedPplDeltaPercent = .05,
            PplAbsRatio = IsolationOptimizationService.DiagnosticRatio(.05, 0),
            KldRatio = IsolationOptimizationService.DiagnosticRatio(6.18, .01)
        };
        string json = System.Text.Json.JsonSerializer.Serialize(witness);

        Assert.Null(witness.PplAbsRatio);
        Assert.Equal(618d, witness.KldRatio!.Value, 10);
        Assert.Contains("\"PplAbsRatio\":null", json);
        Assert.Contains("\"RemovedPplDeltaPercent\":0.05", json);
    }

    [Fact]
    public async Task Sql_filters_near_anchor_requirement_before_limit_and_counts_the_full_eligible_pool()
    {
        using var context = new CandidateDatabaseScope();
        var smaller = PredictionAnchor(10_000, 0.11);
        var larger = PredictionAnchor(20_000, 0.01);
        var last = Recipe(BaselineQuants.Q4_K_M);
        var variedGroups = new[] { TReg.Embeddings, TReg.LmHead, TReg.AttnQ, TReg.AttnOutput,
            TReg.FfnUpGate, TReg.FfnDown, TReg.MoeExperts };
        var configs = Enumerable.Range(0, 125).Select(index =>
        {
            var quant = (HybridQuant)Recipe(BaselineQuants.Q6_K);
            for (int bit = 0; bit < variedGroups.Length; bit++)
                quant.SetLearnedCandidateOverride(variedGroups[bit],
                    (index & (1 << bit)) == 0 ? BaselineQuants.Q6_K : BaselineQuants.Q5_K);
            return (TensorConfig)quant;
        }).Append(last).ToList();
        var store = new RemainingCombinationStore();
        Assert.Equal(126, configs.Select(TensorConfigIdentity.ToKey).Distinct().Count());
        await store.ReplaceAllAsync(configs, "regression fixture");

        using (var connection = new DuckDBConnection($"Data Source={store.GetDatabaseFilePath()}"))
        {
            await connection.OpenAsync();
            using var command = connection.CreateCommand();
            // Every row beats the line. The 125 higher-ranked rows fail the
            // near-anchor requirement; only the row beyond the old LIMIT passes.
            command.CommandText = """
                UPDATE tensor_configs SET PredictedKld = 0.1041, PredictedSizeBytes = 10100,
                    PredictionConfidence = 1, PredictionRank = 1;
                """;
            await command.ExecuteNonQueryAsync();
            command.CommandText = """
                UPDATE tensor_configs SET PredictedKld = 0.057, PredictedSizeBytes = 15000,
                    PredictionRank = 126 WHERE AttnKV = ?;
                """;
            command.Parameters.Add(new DuckDBParameter { Value = last.AttnKV });
            await command.ExecuteNonQueryAsync();
        }

        Assert.Equal(126L, await store.CountBetterThanLinearCandidatesAsync(smaller, larger, 10_000, 20_000));
        Assert.Equal(1L, await store.CountBetterThanLinearCandidatesAsync(smaller, larger,
            10_000, 20_000, 10_000, 20_000, applyNearAnchorRequirement: true));
        var rows = await store.QueryBetterThanLinearCandidatesAsync(
            Snapshot(smaller.Config, 10_000, 0.11), Snapshot(larger.Config, 20_000, 0.01), smaller, larger,
            10_000, 20_000, 10_000, 20_000, HybridSelectionReason.InteriorSubspaceDiscovery,
            "regression", 125);
        Assert.Equal(TensorConfigIdentity.ToKey(last), TensorConfigIdentity.ToKey(Assert.Single(rows).Prediction.Config));

        using (var connection = new DuckDBConnection($"Data Source={store.GetDatabaseFilePath()}"))
        {
            await connection.OpenAsync();
            using var command = connection.CreateCommand();
            command.CommandText = "UPDATE tensor_configs SET PredictedKld = 0.061 WHERE PredictionRank = 126;";
            await command.ExecuteNonQueryAsync();
        }
        var rescue = await store.QueryBetterThanLinearCandidatesAsync(
            Snapshot(smaller.Config, 10_000, 0.11), Snapshot(larger.Config, 20_000, 0.01), smaller, larger,
            10_000, 20_000, 10_000, 20_000, HybridSelectionReason.InteriorSubspaceDiscovery,
            "bounded near miss", 1, minimumPredictedGain: -0.0015);
        var nearMiss = Assert.Single(rescue);
        Assert.Equal(TensorConfigIdentity.ToKey(last), TensorConfigIdentity.ToKey(nearMiss.Prediction.Config));
        Assert.True(nearMiss.PredictedGainOverLine < 0d);

        Assert.Equal(0L, await store.CountBetterThanLinearCandidatesAsync(smaller, larger,
            10_000, 11_000, 15_000, 16_000, applyNearAnchorRequirement: true));
        Assert.Empty(await store.QueryBetterThanLinearCandidatesAsync(
            Snapshot(smaller.Config, 10_000, 0.11), Snapshot(larger.Config, 20_000, 0.01), smaller, larger,
            10_000, 11_000, 15_000, 16_000, HybridSelectionReason.InteriorSubspaceDiscovery, "empty", 125));
    }

    [Fact]
    public async Task Sql_and_in_memory_near_anchor_conditions_agree_at_boundaries_and_zero_span()
    {
        var previous = Config.Current;
        Config.Load(MagicQuantYamlConfig.CreateDefault());
        try
        {
            using var connection = new DuckDBConnection("Data Source=:memory:");
            await connection.OpenAsync();
            foreach (var requirement in new[]
            {
                NearAnchorGainRequirement.Create(PredictionAnchor(10_000, .11), PredictionAnchor(20_000, .01)),
                NearAnchorGainRequirement.Create(PredictionAnchor(10_000, .11), PredictionAnchor(10_000, .01)),
                new NearAnchorGainRequirement(ulong.MaxValue - 10_000, 10_000, .02, .005)
            })
            {
                foreach (var (distance, gain) in new[]
                {
                    (0UL, requirement.RequiredGain - 1e-6),
                    (200UL, requirement.RequiredGain),
                    (200UL, requirement.RequiredGain - 1e-6),
                    (201UL, 0d)
                })
                {
                    ulong size = requirement.SmallAnchorSize + distance;
                    using var command = connection.CreateCommand();
                    command.CommandText = $"SELECT {NearAnchorGainRequirement.SqlPredicate} FROM " +
                        "(SELECT CAST(? AS UBIGINT) AS PredictedSizeBytes, CAST(? AS DOUBLE) AS Gain) candidate;";
                    foreach (var value in requirement.SqlParameters.Append((object)size).Append(gain))
                        command.Parameters.Add(new DuckDBParameter { Value = value });
                    bool actual = Convert.ToBoolean(await command.ExecuteScalarAsync());
                    Assert.Equal(requirement.Passes(size, gain), actual);
                }
            }
        }
        finally { Config.Load(previous); }
    }

    [Theory]
    [InlineData(false, 17_000UL)]
    [InlineData(true, 20_000UL)]
    public void Complete_coverage_extends_the_last_window_without_adding_attempt_windows(bool enabled, ulong expectedEnd)
    {
        ulong first = InteriorWindowPlanner.End(10_000, 20_000, 10_000, .35, false, enabled);
        ulong second = InteriorWindowPlanner.End(10_000, 20_000, first, .35, true, enabled);
        Assert.Equal(13_500UL, first);
        Assert.Equal(expectedEnd, second);
        Assert.Equal(10_000UL, InteriorWindowPlanner.End(10_000, 10_000, 10_000, .35, true, enabled));
        Assert.Equal(ulong.MaxValue, InteriorWindowPlanner.End(ulong.MaxValue - 100, ulong.MaxValue,
            ulong.MaxValue - 1, 1, true, enabled));
    }

    [Fact]
    public void Rescue_preserves_the_published_KV_improvement_but_rejects_worse_or_invalid_states()
    {
        var evidence = RescueEvidence();
        var queue = IsolationRescuePlanner.Select(new[]
        {
            evidence,
            evidence with { CandidateBaselineId = BaselineQuants.Q4_K_M.UniqueId, CandidateKld = .005 },
            evidence with { CandidateBaselineId = BaselineQuants.Q5_K.UniqueId, CandidateSizeBytes = evidence.AnchorSizeBytes + 1 },
            evidence with { CandidateBaselineId = BaselineQuants.Q8_0.UniqueId },
            evidence with { CandidateKld = double.NaN }
        }, 1, 1e-8);

        Assert.Equal(evidence, Assert.Single(queue));
        Assert.Empty(IsolationRescuePlanner.Select([evidence], 0, 1e-8));
        Assert.False(MagicQuantYamlConfig.CreateDefault().IsolationPruning.KldSizeRescueEnabled);
        Assert.False(MagicQuantYamlConfig.CreateDefault().CandidateSelection.CompleteInteriorCoverage);
    }

    [Fact]
    public void Rescue_plans_are_bounded_contextual_swaps_and_do_not_remove_global_bans()
    {
        var group = TReg.AttnKV;
        var baseline = BaselineQuants.Q6_K;
        bool alreadyBanned = RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, baseline);
        if (!alreadyBanned) RuntimeSearchSpace.BanCombinationCandidateForGroup(group, baseline, "test", "secondary heuristic");
        try
        {
            var contexts = new[]
            {
                Snapshot(Context(BaselineQuants.Q8_0), 20_000, .01),
                Snapshot(Context(BaselineQuants.Q6_K), 18_000, .02),
                Snapshot(Context(BaselineQuants.Q4_K_M), 16_000, .03)
            };
            var plans = IsolationRescuePlanner.BuildPlans([RescueEvidence()], contexts, 3, [TReg.AttnKV, TReg.FfnUpGate]);
            Assert.Equal(3, plans.Count);
            Assert.Equal(3, plans.Select(x => TensorConfigIdentity.ToKey((TensorConfig)x.Quant)).Distinct().Count());
            Assert.All(plans, plan =>
            {
                Assert.Equal(baseline.UniqueId, plan.Quant.GetRequiredTensor(group).CandidateBaseline!.UniqueId);
                Assert.Equal(plan.Incumbent.Config.FfnUpGate, ((TensorConfig)plan.Quant).FfnUpGate);
            });
            Assert.Single(IsolationRescuePlanner.BuildPlans([RescueEvidence()], contexts, 1, [group, TReg.FfnUpGate]));
            Assert.Empty(IsolationRescuePlanner.BuildPlans([RescueEvidence()], contexts, 0, [group]));
            Assert.Empty(IsolationRescuePlanner.BuildPlans([RescueEvidence()], contexts, 3, [TReg.FfnUpGate]));
            Assert.Empty(IsolationRescuePlanner.BuildPlans([RescueEvidence()],
                [Snapshot(Recipe(BaselineQuants.Q5_K), 15_000, .02)], 3, [group]));
            Assert.True(RuntimeSearchSpace.IsCombinationCandidateRuntimeBannedForGroup(group, baseline));
        }
        finally
        {
            if (!alreadyBanned) RuntimeSearchSpace.UnbanCombinationCandidateForGroup(group, baseline, "test-cleanup", "restore");
        }
    }

    [Fact]
    public async Task Harmful_probe_reconciles_its_better_reference_even_when_the_hypothesis_was_rejected()
    {
        var reference = Snapshot(Recipe(BaselineQuants.Q6_K), 10_000, .01);
        var probe = Snapshot(Recipe(BaselineQuants.Q8_0), 10_000, .02);
        var observation = Observation(reference, probe);
        observation.Accepted = false;
        observation.RuleDirection = AnomalyRuleDirection.Harmful.ToString();
        var current = new[] { reference, probe }.ToDictionary(x => TensorConfigIdentity.ToKey(x.Config));

        var reconciled = await ContextualMeasurementReconciler.ResolveAsync([observation],
            (config, _) => Task.FromResult<BenchmarkSnapshotRecord?>(current[TensorConfigIdentity.ToKey(config)]), default);

        Assert.Equal(2, reconciled.Snapshots.Count);
        Assert.Null(reconciled.BestBeneficialProbe);
        Assert.All(reconciled.Resolutions, x => Assert.Equal("included", x.Status));
        Assert.Equal(TensorConfigIdentity.ToKey(reference.Config),
            TensorConfigIdentity.ToKey(Assert.Single(MeasuredFrontierArchive.Frontier(reconciled.Snapshots)).Config));
    }

    [Fact]
    public async Task Context_reconciliation_cannot_promote_an_observation_without_matching_current_measurement()
    {
        var reference = Snapshot(Recipe(BaselineQuants.Q6_K), 10_000, .01);
        var probe = Snapshot(Recipe(BaselineQuants.Q8_0), 10_000, .02);
        var observation = Observation(reference, probe);
        var currentProbe = Snapshot(probe.Config, probe.SizeBytes, .03);
        var result = await ContextualMeasurementReconciler.ResolveAsync([observation],
            (config, _) => Task.FromResult<BenchmarkSnapshotRecord?>(
                TensorConfigIdentity.ToKey(config) == TensorConfigIdentity.ToKey(probe.Config) ? currentProbe : null), default);

        Assert.Empty(result.Snapshots);
        Assert.Contains(result.Resolutions, x => x.Role == "reference" && x.Status == "current_measurement_unavailable_or_incompatible");
        Assert.Contains(result.Resolutions, x => x.Role == "probe" && x.Status == "observation_kld_mismatch");
    }

    [Fact]
    public void Unspaced_archive_preserves_close_budget_options_and_does_not_pick_optimistic_repeats()
    {
        var first = Snapshot(Recipe(BaselineQuants.Q6_K), 10_000, .02);
        var close = Snapshot(Recipe(BaselineQuants.Q5_K), 10_100, .019);
        Assert.Equal(2, MeasuredFrontierArchive.Frontier([first, close]).Count);
        var optimisticOld = Snapshot(first.Config, first.SizeBytes, .001);
        Assert.Equal(first.Kld, Assert.Single(MeasuredFrontierArchive.Measurements([optimisticOld, first])).Kld);
        Assert.Empty(MeasuredFrontierArchive.Measurements([Snapshot(first.Config, 0, .01)]));
    }

    private static IsolationRescueCandidate RescueEvidence() => new()
    {
        GroupId = TReg.AttnKV.UniqueId, GroupName = TReg.AttnKV.Name,
        CandidateBaselineId = BaselineQuants.Q6_K.UniqueId, CandidateName = "Q6_K",
        AnchorBaselineId = BaselineQuants.Q8_0.UniqueId, AnchorName = "Q8_0",
        CandidateSizeBytes = 68_882_127_264, CandidateKld = .004395,
        AnchorSizeBytes = 68_887_206_304, AnchorKld = .004491,
        OriginalRemovalReason = "small size gain; |PPL| ratio 5.5471"
    };

    private static TensorConfig Recipe(BaselineQuants kv)
    {
        var quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0);
        quant.SetLearnedCandidateOverride(TReg.AttnKV, kv);
        return (TensorConfig)quant;
    }

    private static TensorConfig Context(BaselineQuants ffn)
    {
        var quant = HybridQuant.CreatePureBaseline(BaselineQuants.Q8_0);
        quant.SetLearnedCandidateOverride(TReg.FfnUpGate, ffn);
        return (TensorConfig)quant;
    }

    private static BenchmarkSnapshotRecord Snapshot(TensorConfig config, ulong size, double kld) => new()
    {
        Config = config, Quant = (HybridQuant)config, DisplayName = TensorConfigIdentity.ToKey(config),
        IsHybrid = true, SizeBytes = size, Kld = kld, Ppl = 5
    };

    private static PredictedAnchorRow PredictionAnchor(ulong size, double kld)
    {
        var config = Recipe(BaselineQuants.Q8_0);
        return new PredictedAnchorRow
        {
            Config = config, ConfigKey = TensorConfigIdentity.ToKey(config), DisplayName = "anchor",
            BaselineCanonicalKey = "anchor", PredictedKld = kld, PredictedSizeBytes = size
        };
    }

    private static AnomalyProbeObservation Observation(BenchmarkSnapshotRecord reference, BenchmarkSnapshotRecord probe) => new()
    {
        ReferenceTensorCombo = new TensorCombo(reference.Config), ProbeTensorCombo = new TensorCombo(probe.Config),
        ReferenceTensorConfigKey = TensorConfigIdentity.ToKey(reference.Config), ProbeTensorConfigKey = TensorConfigIdentity.ToKey(probe.Config),
        ReferenceActualKld = reference.Kld, ActualKld = probe.Kld,
        IsContextualAnomalyProbe = true, AllActiveGroupsExplicit = true
    };

    private sealed class CandidateDatabaseScope : IDisposable
    {
        private readonly string directory = Path.Combine(Path.GetTempPath(), "mq-selection-tests-" + Guid.NewGuid().ToString("N"));
        private readonly string? previousDirectory = Cache.ModelMagicQuantDirectory;
        private readonly string previousModel = Cache.CurrentModelId;
        private readonly MagicQuantYamlConfig previousConfig = Config.Current;

        public CandidateDatabaseScope()
        {
            Directory.CreateDirectory(directory);
            Cache.ModelMagicQuantDirectory = directory;
            Cache.CurrentModelId = "selection-regression";
            Config.Load(MagicQuantYamlConfig.CreateDefault());
        }

        public void Dispose()
        {
            Cache.ModelMagicQuantDirectory = previousDirectory;
            Cache.CurrentModelId = previousModel;
            Config.Load(previousConfig);
            Directory.Delete(directory, recursive: true);
        }
    }
}
