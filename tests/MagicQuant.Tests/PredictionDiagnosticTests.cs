using System.Globalization;
using System.Text.Json;
using DuckDB.NET.Data;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;
using Xunit;

namespace MagicQuant.Tests;

public sealed class PredictionDiagnosticTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(8193)]
    public async Task Pava_appends_all_singletons_across_batches_and_restarts(int count)
    {
        using var connection = new DuckDBConnection("Data Source=:memory:");
        await connection.OpenAsync();
        using var cmd = connection.CreateCommand();
        cmd.CommandText = $"""
            CREATE TEMP TABLE temp_prediction_order AS
            SELECT i::UBIGINT AS PredictionOrdinal, i::DOUBLE AS InteractionKld
            FROM range(1, {count + 1}) t(i);
            """;
        await cmd.ExecuteNonQueryAsync();
        for (int run = 0; run < 2; run++)
        {
            await DuckDbPredictionMaterializationService.BuildPavaBlocksAsync(connection, default);
            cmd.CommandText = """
                SELECT count(*) FROM temp_pava_blocks
                WHERE StartOrdinal = EndOrdinal AND ProjectedKld = StartOrdinal
                  AND BlockCount = 1 AND MeanAdjustment = 0;
                """;
            Assert.Equal((long)count, await cmd.ExecuteScalarAsync());
        }
    }

    [Fact]
    public async Task Staging_counts_generated_rows_even_when_marked_virtual()
    {
        using var connection = new DuckDBConnection("Data Source=:memory:");
        await connection.OpenAsync();
        using var command = connection.CreateCommand();
        command.CommandText = CombinationDuckDbSchema.CreateTableSql + """
            INSERT INTO tensor_configs (IsVirtualPredictionAnchor, IsInsertedVirtualAnchor)
            VALUES (FALSE, FALSE), (TRUE, FALSE), (TRUE, TRUE);
            """;
        await command.ExecuteNonQueryAsync();

        Assert.Equal((3L, 2L, 1L), await QuantDatabaseService.GetStagingPopulationAsync(connection));
    }

    [Fact]
    public void A_constant_predictor_gets_half_credit_and_no_defined_tau()
    {
        var summary = PredictionValidationService.BuildSummary(
            [Row(.01, .02), Row(.02, .02), Row(.03, .02)]);

        Assert.Equal(50d, summary.PairwiseAccuracyPercent);
        Assert.Null(summary.KendallTauB);
        Assert.Equal(3, summary.OrderableActualPairs);
        Assert.Equal(3, summary.TiedPredictedPairs);
        Assert.Equal(0, summary.ConcordantPairs);
    }

    [Fact]
    public void Actual_ties_are_not_counted_as_correct_predictions()
    {
        // One actual-only tie, two concordant pairs. Tau-b penalizes the tie.
        var summary = PredictionValidationService.BuildSummary(
            [Row(.01, .01), Row(.01, .02), Row(.03, .03)]);
        Assert.Equal(100d, summary.PairwiseAccuracyPercent);
        Assert.Equal(2, summary.ConcordantPairs);
        Assert.Equal(2, summary.OrderableActualPairs);
        Assert.Equal(1, summary.TiedActualPairs);
        Assert.Equal(2d / Math.Sqrt(6d), summary.KendallTauB!.Value, 12);

        var noOrder = PredictionValidationService.BuildSummary([Row(.01, .01), Row(.01, .02)]);
        Assert.Null(noOrder.PairwiseAccuracyPercent);
        Assert.Null(noOrder.KendallTauB);
        Assert.Equal(0, noOrder.ConcordantPairs);
    }

    [Fact]
    public void Incomplete_rows_remain_in_coverage_and_undefined_metrics_are_null()
    {
        var missing = Row(.01, double.PositiveInfinity);
        missing.IsPredictable = false;
        var summary = PredictionValidationService.BuildSummary([missing]);
        Assert.Equal(1, summary.RowCount);
        Assert.Equal(0, summary.PredictableCount);
        Assert.Equal(1, summary.UnpredictableCount);
        Assert.Equal(1, summary.SizePredictableCount);
        Assert.Null(summary.Mae);
        Assert.Null(summary.Rmse);
        Assert.Null(summary.PairwiseAccuracyPercent);

        var mixed = PredictionValidationService.BuildSummary([missing, Row(.01, .02)]);
        Assert.Equal(2, mixed.RowCount);
        Assert.Equal(1, mixed.PredictableCount);
        Assert.Equal(.01d, mixed.Mae!.Value, 12);
    }

    [Fact]
    public void Json_preserves_raw_scores_coverage_and_honest_diagnostic_scope()
    {
        var scored = Row(.011, .0155);
        scored.AdditiveKld = .01;
        scored.InteractionKld = .02;
        scored.ProjectedKld = .0155;
        var missing = Row(.025, double.PositiveInfinity);
        missing.IsPredictable = false;
        missing.InteractionKld = missing.ProjectedKld = double.PositiveInfinity;
        var rows = new[] { scored, missing };
        var predictions = new RankSafePredictionSet { Rows = rows, FitTrainingConfigKeys = ["training-only"] };
        using var json = JsonDocument.Parse(PredictionValidationService.BuildJson(
            PredictionValidationService.BuildSummary(rows), rows, predictions,
            "coefficient_holdout_subset_diagnostic", ["held-out"]));
        var root = json.RootElement;
        Assert.Equal(1, root.GetProperty("schema_version").GetInt32());
        Assert.Equal("coefficient_holdout_subset_diagnostic", root.GetProperty("mode").GetString());
        Assert.False(root.GetProperty("production_replay").GetBoolean());
        Assert.Equal(2, root.GetProperty("summary").GetProperty("row_count").GetInt32());
        var records = root.GetProperty("records");
        Assert.Equal(.02, records[0].GetProperty("raw_interaction_kld").GetDouble());
        Assert.Equal(.0155, records[0].GetProperty("projected_kld").GetDouble());
        Assert.True(records[0].GetProperty("projection_changed_score").GetBoolean());
        Assert.Equal(JsonValueKind.Null, records[0].GetProperty("selection_eligible").ValueKind);
        Assert.Equal("incomplete", records[1].GetProperty("prediction_coverage").GetString());
        Assert.Equal(JsonValueKind.Null, records[1].GetProperty("predicted_kld").ValueKind);
    }

    [Fact]
    public void Quantized_pure_KLD_is_a_target_not_an_input_feature_and_native_stays_zero()
    {
        var first = Model(pureQ8Kld: .9);
        var second = Model(pureQ8Kld: 9d);
        TensorConfig pureQ8 = first.PureQ8.Config;
        var a = RankSafeKldPredictionService.PredictFromContext(pureQ8, first, new());
        var b = RankSafeKldPredictionService.PredictFromContext(pureQ8, second, new());

        Assert.Equal(.011, a.AdditiveKld, 12);
        Assert.Equal(a.AdditiveKld, b.AdditiveKld);
        Assert.Equal(TensorConfigIdentity.ToKey(pureQ8), TensorConfigIdentity.ToKey(a.Config));
        Assert.NotEqual(TensorConfigIdentity.ToKey(a.Config), TensorConfigIdentity.ToKey(a.PredictionConfig));
        Assert.Equal(BaselineQuants.EncodeTensorConfigGroupSlot(BaselineQuants.Q8_0), a.PredictionConfig.Embeddings);
        Assert.Contains(a.Notes, note => note.Contains("parity of uncovered tensor assignments", StringComparison.Ordinal));

        var native = RankSafeKldPredictionService.PredictFromContext(
            first.PureSnapshotsByBaselineId[BaselineQuants.BF16_Hybrid.UniqueId].Config, first, new());
        Assert.Equal(0d, native.AdditiveKld);
        Assert.Equal(0d, native.PredictedKld);
    }

    [Fact]
    public void Measured_only_external_baseline_does_not_require_isolation_for_prediction_fit()
    {
        var baseline = BaselineQuants.RegisterCustomExternalBaseline(new BaselineQuants.ExternalBaselineRegistration
        {
            CanonicalKey = "test:measured-only",
            DisplayName = "MEASURED_ONLY_Q4",
            QuantizeBaseArgumentName = "Q4_K_M",
            Repository = "test/repository",
            RepositoryFileName = "q4.gguf",
            OwnerShortName = "test",
            BaselineFamilyName = "Q4_K_M",
            TensorScheme = TensorWeightScheme.Q4_K,
            AddAsLearningBaseline = true,
            BitRange = 4,
        });
        try
        {
            var context = Model();
            var measured = Snapshot(Recipe(baseline, null, null), .03);
            Assert.Empty(RankSafeKldPredictionService.BuildFitRows(context, [measured], new HashSet<string>()));
            Assert.Contains(context.Notes, note => note.Contains("measured comparison baseline", StringComparison.Ordinal));
            Assert.Equal(.03, measured.Kld);
        }
        finally
        {
            BaselineQuants.ResetDynamicCustomBaselines();
        }
    }

    [Fact]
    public void Coefficient_holdout_removes_targets_and_canonical_aliases_before_fitting()
    {
        var previous = Config.Current;
        var config = MagicQuantYamlConfig.CreateDefault();
        config.Prediction.MinimumFitRows = 3;
        Config.Load(config);
        try
        {
            var model = Model();
            var original = Recipe(BaselineQuants.Q4_K_M, BaselineQuants.Q6_K, null);
            Assert.True(RankSafeKldPredictionService.TryCanonicalizeBenchmarkSnapshotConfigForPrediction(
                original, model, out var canonical, out _));
            var excluded = RankSafeKldPredictionService.BuildFitExclusionKeys(model, [original]);
            Assert.Contains(TensorConfigIdentity.ToKey(original), excluded);
            Assert.Contains(TensorConfigIdentity.ToKey(canonical), excluded);

            var training = new[]
            {
                Snapshot(Recipe(BaselineQuants.Q8_0, BaselineQuants.Q4_K_M, BaselineQuants.Q4_K_M), .03),
                Snapshot(Recipe(BaselineQuants.Q8_0, BaselineQuants.Q6_K, BaselineQuants.Q6_K), .02),
                Snapshot(Recipe(BaselineQuants.Q8_0, BaselineQuants.Q8_0, BaselineQuants.Q6_K), .016)
            };
            var before = RankSafeKldPredictionService.BuildFitRows(model,
                training.Concat([Snapshot(original, .001), Snapshot(canonical, .002)]).ToList(), excluded);
            var after = RankSafeKldPredictionService.BuildFitRows(model,
                training.Concat([Snapshot(original, 1000), Snapshot(canonical, 2000)]).ToList(), excluded);
            Assert.Equal(3, before.Count);
            Assert.DoesNotContain(before, row => excluded.Contains(TensorConfigIdentity.ToKey(row.Config)));
            var fitBefore = RankSafeKldPredictionService.FitInteractionModel(before, model);
            var fitAfter = RankSafeKldPredictionService.FitInteractionModel(after, model);
            Assert.False(fitBefore.UsedFallback);
            Assert.Equal(fitBefore.Alpha, fitAfter.Alpha);
            Assert.Equal(fitBefore.Beta, fitAfter.Beta);
            Assert.Equal(fitBefore.BitStressThreshold, fitAfter.BitStressThreshold);
            Assert.Equal(fitBefore.FitMae, fitAfter.FitMae);
        }
        finally { Config.Load(previous); }
    }

    [Fact]
    public void Input_feature_observations_cannot_be_mislabelled_as_held_out()
    {
        var model = Model();
        foreach (var snapshot in new[] { model.PureQ8, model.Q8BaseOnly, model.IsolationByGroupAndBaseline.Values.First() })
        {
            var error = Assert.Throws<InvalidOperationException>(() =>
                RankSafeKldPredictionService.BuildFitExclusionKeys(model, [snapshot.Config]));
            Assert.Contains("input to prediction", error.Message);
        }
    }

    [Fact]
    public async Task Sql_materialization_retains_raw_interaction_reversal_and_matches_Csharp_projection()
    {
        using var connection = new DuckDBConnection("Data Source=:memory:");
        await connection.OpenAsync();
        var a = Recipe(BaselineQuants.Q8_0, BaselineQuants.Q4_K_M, BaselineQuants.Q4_K_M);
        var b = Recipe(BaselineQuants.Q8_0, BaselineQuants.Q6_K, BaselineQuants.Q6_K);
        using (var command = connection.CreateCommand())
        {
            command.CommandText = CombinationDuckDbSchema.CreateTableSql + $"""
                INSERT INTO tensor_configs ({CombinationDuckDbSchema.SlotColumnList}) VALUES ({SqlSlots(a)}), ({SqlSlots(b)});
                CREATE TEMP TABLE temp_prediction_work AS
                SELECT *, CAST(ROW_NUMBER() OVER (ORDER BY Embeddings) AS UBIGINT) AS PredictionWorkId,
                    CASE WHEN Embeddings = {a.Embeddings} THEN 0.010 ELSE 0.011 END AS AdditiveKldWork
                FROM tensor_configs;
                UPDATE temp_prediction_work SET AdditiveKld = AdditiveKldWork;
                CREATE TEMP TABLE temp_work_cross_term AS
                SELECT PredictionWorkId, CASE WHEN Embeddings = {a.Embeddings} THEN 0.0004 ELSE 0.0 END AS CrossTerm
                FROM temp_prediction_work;
                CREATE TEMP TABLE temp_prediction_order AS
                SELECT CAST(ROW_NUMBER() OVER (ORDER BY AdditiveKld) AS UBIGINT) AS PredictionOrdinal,
                    PredictionWorkId, AdditiveKld,
                    CASE WHEN Embeddings = {a.Embeddings} THEN 0.020 ELSE 0.011 END AS InteractionKld,
                    CAST(CASE WHEN Embeddings = {a.Embeddings} THEN 200 ELSE 100 END AS UBIGINT) AS PredictedSizeBytes
                FROM temp_prediction_work;
                """;
            await command.ExecuteNonQueryAsync();
        }
        await DuckDbPredictionMaterializationService.BuildPavaBlocksAsync(connection, default);
        await DuckDbPredictionMaterializationService.PersistProjectedPredictionsAsync(connection, Model(), default);

        var first = Row(.02, .02);
        first.AdditiveKld = .010;
        first.InteractionKld = .020;
        first.PredictedSizeBytes = 200;
        var second = Row(.011, .011);
        second.AdditiveKld = .011;
        second.InteractionKld = .011;
        second.PredictedSizeBytes = 100;
        RankSafeKldPredictionService.ApplyRankSafeProjection([first, second]);
        Assert.Equal(.0155, first.ProjectedKld, 12);
        Assert.Equal(first.ProjectedKld, second.ProjectedKld);

        using var verify = connection.CreateCommand();
        verify.CommandText = "SELECT AdditiveKld, CrossTerm, RawInteractionKld, ProjectedKld, PredictedKld, FinalPredictedKld, PredictionRank FROM tensor_configs ORDER BY AdditiveKld;";
        using var reader = await verify.ExecuteReaderAsync();
        Assert.True(await reader.ReadAsync());
        Assert.Equal(.010, Convert.ToDouble(reader.GetValue(0)), 12);
        Assert.Equal(.0004, Convert.ToDouble(reader.GetValue(1)), 12);
        Assert.Equal(.020, Convert.ToDouble(reader.GetValue(2)), 12);
        Assert.Equal(first.ProjectedKld, Convert.ToDouble(reader.GetValue(3)), 12);
        Assert.Equal(first.ProjectedKld, Convert.ToDouble(reader.GetValue(4)), 12);
        Assert.Equal(first.ProjectedKld, Convert.ToDouble(reader.GetValue(5)), 12);
        Assert.Equal(2UL, Convert.ToUInt64(reader.GetValue(6))); // Smaller tied candidate goes first.
        Assert.True(await reader.ReadAsync());
        Assert.Equal(.011, Convert.ToDouble(reader.GetValue(2)), 12);
        Assert.Equal(second.ProjectedKld, Convert.ToDouble(reader.GetValue(3)), 12);
        Assert.Equal(1UL, Convert.ToUInt64(reader.GetValue(6)));
    }

    [Fact]
    public void Subset_projection_is_not_a_frozen_production_score()
    {
        var whole = RankSafeKldPredictionService.Pava([.02, .011]);
        var subset = RankSafeKldPredictionService.Pava([.011]);
        Assert.Equal(.0155, whole[1], 12);
        Assert.Equal(.011, subset[0]);
        Assert.NotEqual(whole[1], subset[0]);
    }

    private static RankSafePredictionRow Row(double actual, double predicted) => new()
    {
        Config = Recipe(BaselineQuants.Q8_0, BaselineQuants.Q6_K, BaselineQuants.Q4_K_M),
        PredictionConfig = Recipe(BaselineQuants.Q8_0, BaselineQuants.Q6_K, BaselineQuants.Q4_K_M),
        ActualKld = actual,
        PredictedKld = predicted,
        ActualSizeBytes = 1000,
        PredictedSizeBytes = 1000
    };

    private static TensorConfig Recipe(BaselineQuants carrier, BaselineQuants? embeddings, BaselineQuants? lmHead) => new(
        carrier.UniqueId,
        embeddings is null ? (byte)0 : BaselineQuants.EncodeTensorConfigGroupSlot(embeddings),
        lmHead is null ? (byte)0 : BaselineQuants.EncodeTensorConfigGroupSlot(lmHead),
        0, 0, 0, 0, 0, 0, 0);

    private static BenchmarkSnapshotRecord Snapshot(TensorConfig config, double kld, ulong size = 900_000) => new()
    {
        Config = config,
        Quant = (HybridQuant)config,
        Kld = kld,
        Ppl = 10,
        SizeBytes = size
    };

    private static RankSafeKldPredictionService.RankSafePredictionModel Model(double pureQ8Kld = .9)
    {
        TensorGroup[] groups = [TReg.Embeddings, TReg.LmHead];
        var q8 = Snapshot(Recipe(BaselineQuants.Q8_0, null, null), pureQ8Kld);
        var native = Snapshot(Recipe(BaselineQuants.BF16_Hybrid, null, null), 9d, 1_000_000);
        var baseOnly = Snapshot(Recipe(BaselineQuants.Q8_0, BaselineQuants.BF16_Hybrid, BaselineQuants.BF16_Hybrid), .003, 1_000_000);
        var isolation = new Dictionary<(byte GroupId, byte BaselineId), BenchmarkSnapshotRecord>();
        var baselines = new[] { BaselineQuants.Q8_0, BaselineQuants.Q6_K, BaselineQuants.Q4_K_M };
        for (int i = 0; i < baselines.Length; i++)
        {
            var baseline = baselines[i];
            isolation[(TReg.Embeddings.UniqueId, baseline.UniqueId)] = Snapshot(
                Recipe(BaselineQuants.Q8_0, baseline, BaselineQuants.BF16_Hybrid), .005 * (i + 1));
            isolation[(TReg.LmHead.UniqueId, baseline.UniqueId)] = Snapshot(
                Recipe(BaselineQuants.Q8_0, BaselineQuants.BF16_Hybrid, baseline), .006 * (i + 1));
        }
        return new(groups, q8, baseOnly,
            new() { [BaselineQuants.Q8_0.UniqueId] = q8, [BaselineQuants.BF16_Hybrid.UniqueId] = native },
            new() { [BaselineQuants.Q8_0.UniqueId] = baseOnly }, isolation, new(), Array.Empty<string>());
    }

    private static string SqlSlots(TensorConfig config) => string.Join(", ",
        TensorConfigIdentity.ToKey(config).Split(':').Select(x => byte.Parse(x, CultureInfo.InvariantCulture)));
}
