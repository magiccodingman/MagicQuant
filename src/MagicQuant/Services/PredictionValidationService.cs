using System.Globalization;
using System.Text;
using System.Text.Json;
using MagicQuant.Models;
using MQ.DB;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Spectre.Console;

namespace MagicQuant.Services;

/// <summary>
/// Offline reconstruction/coefficient-holdout diagnostic. Its PAVA population is
/// the requested measured subset; it is not a replay of production eligibility,
/// whole-universe projection, or post-projection anomaly rules.
/// </summary>
public sealed class PredictionValidationService
{
    private readonly HybridBenchmarkRepository _repository;
    private readonly RankSafeKldPredictionService _predictionService;

    public PredictionValidationService(
        HybridBenchmarkRepository repository,
        RankSafeKldPredictionService predictionService)
    {
        _repository = repository;
        _predictionService = predictionService;
    }

    public async Task<PredictionValidationExportResult> ExportAsync(
        string outputDirectory,
        CancellationToken ct = default,
        IReadOnlyCollection<string>? holdoutConfigKeys = null)
    {
        Directory.CreateDirectory(outputDirectory);

        var available = await _repository.LoadAllBenchmarkSnapshotsForCurrentContextAsync(
            category: (byte)BenchmarkCategory.General,
            strictImatrixContext: true,
            ct: ct);

        if (available.Count == 0)
            throw new InvalidOperationException("No category=General benchmark snapshots were found for the active scoped model/imatrix context.");

        var requestedKeys = (holdoutConfigKeys ?? Array.Empty<string>()).ToHashSet(StringComparer.Ordinal);
        var availableKeys = available.Select(x => TensorConfigIdentity.ToKey(x.Config)).ToHashSet(StringComparer.Ordinal);
        var missing = requestedKeys.Except(availableKeys, StringComparer.Ordinal).ToList();
        if (missing.Count > 0)
            throw new InvalidOperationException($"Holdout configuration keys were not found in the active benchmark bucket: {string.Join(", ", missing)}");

        var actual = available.Where(x => requestedKeys.Count == 0 || requestedKeys.Contains(TensorConfigIdentity.ToKey(x.Config))).ToList();
        string mode = requestedKeys.Count == 0 ? "in_sample_reconstruction" : "coefficient_holdout_subset_diagnostic";
        var configs = actual.Select(x => x.Config).ToList();
        var predictions = await _predictionService.PredictAsync(
            configs, ct, excludedFitConfigs: requestedKeys.Count == 0 ? null : configs);

        var actualByKey = actual.ToDictionary(x => TensorConfigIdentity.ToKey(x.Config), StringComparer.Ordinal);
        var rows = predictions.Rows
            .Where(x => actualByKey.ContainsKey(TensorConfigIdentity.ToKey(x.Config)))
            .ToList();

        foreach (var row in rows)
        {
            var snap = actualByKey[TensorConfigIdentity.ToKey(row.Config)];
            row.ActualKld = snap.Kld;
            row.ActualPpl = snap.Ppl;
            row.ActualSizeBytes = snap.SizeBytes;
        }

        AssignRanks(rows);

        var summary = BuildSummary(rows);
        string csvPath = Path.Combine(outputDirectory, "prediction_validation_general.csv");
        string markdownPath = Path.Combine(outputDirectory, "prediction_validation_general.md");
        string jsonPath = Path.Combine(outputDirectory, "prediction_validation_general.json");

        await File.WriteAllTextAsync(csvPath, BuildCsv(rows), ct);
        await File.WriteAllTextAsync(markdownPath, BuildMarkdown(summary, rows, predictions.Notes, mode), ct);
        await File.WriteAllTextAsync(jsonPath, BuildJson(summary, rows, predictions, mode, requestedKeys), ct);

        PrintSummary(summary, csvPath, markdownPath, jsonPath, mode);

        return new PredictionValidationExportResult
        {
            Summary = summary,
            CsvPath = csvPath,
            MarkdownPath = markdownPath,
            JsonPath = jsonPath,
            Mode = mode,
            Rows = rows
                .OrderByDescending(x => x.AbsoluteKldError)
                .ThenByDescending(x => RankDistance(x))
                .ToList()
        };
    }

    private static void AssignRanks(IReadOnlyList<RankSafePredictionRow> rows)
    {
        foreach (var row in rows)
        {
            row.ActualRank = null;
            row.PredictedRank = null;
        }
        var comparable = rows.Where(IsComparable).ToList();
        int actualRank = 1;
        foreach (var row in comparable.OrderBy(x => x.ActualKld).ThenBy(x => x.ActualSizeBytes ?? ulong.MaxValue))
            row.ActualRank = actualRank++;

        ulong predictedRank = 1;
        foreach (var row in comparable.OrderBy(x => x.PredictedKld).ThenBy(x => x.PredictedSizeBytes))
            row.PredictedRank = predictedRank++;
    }

    internal static bool IsComparable(RankSafePredictionRow row) =>
        row.IsPredictable && double.IsFinite(row.PredictedKld) && double.IsFinite(row.ActualKld);

    internal static RankSafeValidationSummary BuildSummary(IReadOnlyList<RankSafePredictionRow> rows)
    {
        var comparable = rows.Where(IsComparable).ToList();
        int sizePredictableCount = rows.Count(x => x.IsSizePredictable && x.ActualSizeBytes.HasValue);
        if (comparable.Count == 0)
            return new RankSafeValidationSummary { RowCount = rows.Count, SizePredictableCount = sizePredictableCount };

        double mae = comparable.Average(x => x.AbsoluteKldError);
        double rmse = Math.Sqrt(comparable.Average(x => x.SignedKldError * x.SignedKldError));
        double maxAbs = comparable.Max(x => x.AbsoluteKldError);
        double meanSigned = comparable.Average(x => x.SignedKldError);

        long concordant = 0;
        long discordant = 0;
        long tiedPred = 0;
        long tiedActual = 0;
        long tiedBoth = 0;

        for (int i = 0; i < comparable.Count; i++)
        {
            for (int j = i + 1; j < comparable.Count; j++)
            {
                double actualDiff = comparable[i].ActualKld - comparable[j].ActualKld;
                double predDiff = comparable[i].PredictedKld - comparable[j].PredictedKld;

                int actualSign = Math.Sign(actualDiff);
                int predSign = Math.Sign(predDiff);

                if (actualSign == 0 && predSign == 0)
                {
                    tiedBoth++;
                    continue;
                }
                if (actualSign == 0)
                {
                    tiedActual++;
                    continue;
                }
                if (predSign == 0)
                {
                    tiedPred++;
                    continue;
                }

                if (actualSign == predSign)
                    concordant++;
                else
                    discordant++;
            }
        }

        long denominator = concordant + discordant + tiedPred;
        double? pairwise = denominator == 0 ? null : (concordant + 0.5d * tiedPred) * 100d / denominator;
        double tauDenominator = Math.Sqrt(
            (double)(concordant + discordant + tiedPred) * (concordant + discordant + tiedActual));
        double? tau = tauDenominator == 0d ? null : (concordant - discordant) / tauDenominator;

        int ShiftWithin(int maxShift) =>
            comparable.Count(x => x.ActualRank.HasValue && x.PredictedRank.HasValue &&
                            RankDistance(x) <= (ulong)maxShift);

        return new RankSafeValidationSummary
        {
            RowCount = rows.Count,
            PredictableCount = comparable.Count,
            SizePredictableCount = sizePredictableCount,
            Mae = mae,
            Rmse = rmse,
            MaxAbsoluteError = maxAbs,
            MeanSignedError = meanSigned,
            PairwiseAccuracyPercent = pairwise,
            KendallTauB = tau,
            OrderableActualPairs = denominator,
            ConcordantPairs = concordant,
            DiscordantPairs = discordant,
            TiedPredictedPairs = tiedPred + tiedBoth,
            TiedActualPairs = tiedActual + tiedBoth,
            TiedBothPairs = tiedBoth,
            ExactRankMatches = ShiftWithin(0),
            WithinOneRank = ShiftWithin(1),
            WithinTwoRanks = ShiftWithin(2),
            WithinFiveRanks = ShiftWithin(5),
            WithinTenRanks = ShiftWithin(10),
            WithinTwentyRanks = ShiftWithin(20)
        };
    }

    private static string BuildCsv(IReadOnlyList<RankSafePredictionRow> rows)
    {
        var sb = new StringBuilder();
        sb.AppendLine("config_key,display_name,is_hybrid,base_quant,is_size_predictable,predicted_kld,actual_kld,abs_error,signed_error,predicted_rank,actual_rank,rank_shift,predicted_size_bytes,actual_size_bytes,size_abs_error_bytes,size_abs_error_percent,predicted_ppl,actual_ppl,effective_groups,notes,is_predictable,prediction_config_key,additive_kld,cross_term,raw_interaction_kld,projected_kld,projection_adjustment_kld");

        foreach (var row in rows
                     .OrderByDescending(x => x.AbsoluteKldError)
                     .ThenByDescending(x => RankDistance(x)))
        {
            long shift = RankShift(row);
            sb.Append(Csv(TensorConfigIdentity.ToKey(row.Config))).Append(',');
            sb.Append(Csv(HybridBenchmarkRepository.BuildDisplayName(row.Quant))).Append(',');
            sb.Append(row.IsHybrid ? "true" : "false").Append(',');
            sb.Append(Csv(row.Quant.BaseQuant.Names[0])).Append(',');
            sb.Append(row.IsSizePredictable ? "true" : "false").Append(',');
            sb.Append(Format(row.PredictedKld)).Append(',');
            sb.Append(Format(row.ActualKld)).Append(',');
            sb.Append(Format(row.AbsoluteKldError)).Append(',');
            sb.Append(Format(row.SignedKldError)).Append(',');
            sb.Append(row.PredictedRank?.ToString(CultureInfo.InvariantCulture) ?? "").Append(',');
            sb.Append(row.ActualRank?.ToString(CultureInfo.InvariantCulture) ?? "").Append(',');
            sb.Append(row.ActualRank.HasValue && row.PredictedRank.HasValue ? shift.ToString(CultureInfo.InvariantCulture) : "").Append(',');
            sb.Append(row.PredictedSizeBytes.ToString(CultureInfo.InvariantCulture)).Append(',');
            sb.Append(row.ActualSizeBytes?.ToString(CultureInfo.InvariantCulture) ?? "").Append(',');
            long sizeError = row.ActualSizeBytes.HasValue ? (long)row.PredictedSizeBytes - (long)row.ActualSizeBytes.Value : 0L;
            double sizeErrorPct = row.ActualSizeBytes.HasValue && row.ActualSizeBytes.Value > 0
                ? Math.Abs(sizeError) * 100d / row.ActualSizeBytes.Value
                : double.NaN;
            sb.Append(row.ActualSizeBytes.HasValue ? Math.Abs(sizeError).ToString(CultureInfo.InvariantCulture) : "").Append(',');
            sb.Append(row.ActualSizeBytes.HasValue ? Format(sizeErrorPct) : "").Append(',');
            sb.Append(Format(row.PredictedPpl)).Append(',');
            sb.Append(Format(row.ActualPpl)).Append(',');
            sb.Append(Csv(BuildEffectiveGroupSummary(row.Config))).Append(',');
            sb.Append(Csv(string.Join(" | ", row.Notes))).Append(',');
            sb.Append(row.IsPredictable ? "true" : "false").Append(',');
            sb.Append(Csv(TensorConfigIdentity.ToKey(row.PredictionConfig))).Append(',');
            sb.Append(Format(row.AdditiveKld)).Append(',');
            sb.Append(Format(row.CrossTerm)).Append(',');
            sb.Append(Format(row.InteractionKld)).Append(',');
            sb.Append(Format(row.ProjectedKld)).Append(',');
            sb.Append(Format(row.ProjectionAdjustmentKld));
            sb.AppendLine();
        }

        return sb.ToString();
    }

    internal static string BuildJson(
        RankSafeValidationSummary summary,
        IReadOnlyList<RankSafePredictionRow> rows,
        RankSafePredictionSet predictions,
        string mode,
        IReadOnlyCollection<string> requestedHoldoutKeys)
    {
        static double? Finite(double value) => double.IsFinite(value) ? value : null;
        var population = rows.Select(x => TensorConfigIdentity.ToKey(x.Config))
            .OrderBy(x => x, StringComparer.Ordinal).ToList();
        return JsonSerializer.Serialize(new
        {
            schema_version = 1,
            mode,
            generated_at_utc = DateTime.UtcNow,
            prediction_context = new
            {
                model_id = Cache.CurrentModelId,
                architecture_family_id = Cache.CurrentArchitectureFamilyId,
                tensor_group_profile_id = Cache.CurrentTensorGroupProfileId,
                tensor_group_profile_fingerprint = Cache.CurrentTensorGroupProfileFingerprintHash,
                imatrix_identity = Cache.IsImatrixAvailable ? Cache.ActiveImatrixIdentityHash : "off",
                category = "General"
            },
            scoring_scope = "requested_measured_subset_before_anomaly_rules",
            projection_mode = "rank_safe",
            production_replay = false,
            eligibility_scope = "prediction_coverage_only",
            limitations = new[]
            {
                "PAVA depends on the requested subset; scores need not equal full DuckDB materialization.",
                "Production pruning, anomaly rules, candidate eligibility and selection budgets are not replayed.",
                "Coefficient holdout excludes requested configurations and canonical aliases from fitting; input isolation/pure/base-only observations remain shared and cannot themselves be held out.",
                "Tensor-map equivalence between a real artifact and its virtual carrier coordinates is not verified here.",
                "The legacy effective-state key is diagnostic metadata, not an artifact-content hash or evaluation identity."
            },
            fit = predictions.Fit,
            fit_training_config_key_scope = "canonical_prediction_coordinates",
            fit_training_config_keys = predictions.FitTrainingConfigKeys,
            requested_holdout_config_keys = requestedHoldoutKeys.OrderBy(x => x, StringComparer.Ordinal).ToList(),
            score_population_keys = population,
            score_population_key_hash = TensorConfigIdentity.StableHash(string.Join("\n", population)),
            summary,
            records = rows.Select(x => new
            {
                config_key = TensorConfigIdentity.ToKey(x.Config),
                prediction_config_key = TensorConfigIdentity.ToKey(x.PredictionConfig),
                effective_state_key = x.EffectiveStateKey,
                has_unknown_mappings = x.HasUnknownMappings,
                is_predictable = x.IsPredictable,
                is_size_predictable = x.IsSizePredictable,
                prediction_coverage = x.IsPredictable && x.IsSizePredictable && double.IsFinite(x.PredictedKld) ? "covered" : "incomplete",
                selection_eligible = (bool?)null,
                additive_kld = Finite(x.AdditiveKld),
                cross_term = Finite(x.CrossTerm),
                raw_interaction_kld = Finite(x.InteractionKld),
                projected_kld = Finite(x.ProjectedKld),
                predicted_kld = Finite(x.PredictedKld),
                projection_adjustment_kld = Finite(x.ProjectionAdjustmentKld),
                projection_changed_score = double.IsFinite(x.ProjectionAdjustmentKld) && x.ProjectionAdjustmentKld != 0d,
                predicted_size_bytes = x.IsSizePredictable ? (ulong?)x.PredictedSizeBytes : null,
                predicted_rank = x.PredictedRank,
                actual_kld = Finite(x.ActualKld),
                actual_ppl = Finite(x.ActualPpl),
                actual_size_bytes = x.ActualSizeBytes,
                actual_rank_within_comparable_subset = x.ActualRank,
                notes = x.Notes
            }),
            notes = predictions.Notes
        }, new JsonSerializerOptions { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower });
    }

    private static string BuildMarkdown(
        RankSafeValidationSummary summary,
        IReadOnlyList<RankSafePredictionRow> rows,
        IReadOnlyList<string> notes,
        string mode)
    {
        var sb = new StringBuilder();
        sb.AppendLine("# MagicQuant Prediction Reconstruction / Coefficient-Holdout Diagnostic");
        sb.AppendLine();
        sb.AppendLine($"Mode: `{mode}`. This report compares predicted KLD to category=General benchmark KLD in the active scoped model/imatrix bucket.");
        sb.AppendLine();
        sb.AppendLine(mode == "in_sample_reconstruction"
            ? "The same available outcomes participate in fitting. These are reconstruction metrics, not held-out discovery accuracy."
            : "Listed target configurations and their canonical aliases are excluded from coefficient/threshold fitting. Pure, base-only and isolation inputs cannot be held out through this mode because their outcomes are also features. This is a configuration-level coefficient holdout, not a new-corpus or full-production replay.");
        sb.AppendLine();
        sb.AppendLine("PAVA runs over the requested measured subset. The report does not apply production candidate pruning, whole-universe projection, anomaly rules or eligibility gates. Virtual Q8-carrier coordinates do not establish actual tensor-map equivalence for uncovered tensors. Unknown/unpredictable rows remain in the export and coverage denominator.");
        sb.AppendLine();

        sb.AppendLine("## Summary");
        sb.AppendLine();
        sb.AppendLine("| Metric | Value |");
        sb.AppendLine("|---|---:|");
        sb.AppendLine($"| Rows | {summary.RowCount:N0} |");
        sb.AppendLine($"| Comparable predictable rows | {summary.PredictableCount:N0} |");
        sb.AppendLine($"| Unscored/noncomparable rows | {summary.UnpredictableCount:N0} |");
        sb.AppendLine($"| MAE | {Display(summary.Mae)} |");
        sb.AppendLine($"| RMSE | {Display(summary.Rmse)} |");
        sb.AppendLine($"| Max abs error | {Display(summary.MaxAbsoluteError)} |");
        sb.AppendLine($"| Mean signed error | {Display(summary.MeanSignedError)} |");
        sb.AppendLine($"| Tie-aware pairwise accuracy (%) | {Display(summary.PairwiseAccuracyPercent)} |");
        sb.AppendLine($"| Kendall tau-b | {Display(summary.KendallTauB)} |");
        sb.AppendLine($"| Actual-distinct pairs | {summary.OrderableActualPairs:N0} |");
        sb.AppendLine($"| Concordant pairs | {summary.ConcordantPairs:N0} |");
        sb.AppendLine($"| Discordant pairs | {summary.DiscordantPairs:N0} |");
        sb.AppendLine($"| Tied predicted pairs | {summary.TiedPredictedPairs:N0} |");
        sb.AppendLine($"| Tied actual pairs | {summary.TiedActualPairs:N0} |");
        sb.AppendLine($"| Pairs tied in both | {summary.TiedBothPairs:N0} |");
        sb.AppendLine();
        sb.AppendLine("Pairwise accuracy excludes actual ties and gives predicted ties half credit. An all-tied predictor is 50% when actual values differ; no orderable actual pairs yields n/a. Kendall tau-b is n/a for a completely tied axis. Exact ties are numerical equality, not statistical equivalence.");

        var sizeRows = rows.Where(x => x.ActualSizeBytes is > 0 && x.IsSizePredictable).ToList();
        if (sizeRows.Count > 0)
        {
            sb.AppendLine();
            sb.AppendLine("## Size reconstruction");
            sb.AppendLine();
            sb.AppendLine("| Metric | Value |");
            sb.AppendLine("|---|---:|");
            double sizeMaePercent = sizeRows.Average(x => Math.Abs((long)x.PredictedSizeBytes - (long)x.ActualSizeBytes!.Value) * 100d / x.ActualSizeBytes!.Value);
            double sizeMaxPercent = sizeRows.Max(x => Math.Abs((long)x.PredictedSizeBytes - (long)x.ActualSizeBytes!.Value) * 100d / x.ActualSizeBytes!.Value);
            sb.AppendLine($"| Size-safe rows | {sizeRows.Count:N0} |");
            sb.AppendLine($"| Size MAE % | {sizeMaePercent:0.0000}% |");
            sb.AppendLine($"| Size max abs % | {sizeMaxPercent:0.0000}% |");
        }
        sb.AppendLine();

        sb.AppendLine("## Rank movement");
        sb.AppendLine();
        sb.AppendLine("| Window | Count | Percent |");
        sb.AppendLine("|---|---:|---:|");
        AppendRankWindow(sb, "Exact", summary.ExactRankMatches, summary.PredictableCount);
        AppendRankWindow(sb, "Within 1", summary.WithinOneRank, summary.PredictableCount);
        AppendRankWindow(sb, "Within 2", summary.WithinTwoRanks, summary.PredictableCount);
        AppendRankWindow(sb, "Within 5", summary.WithinFiveRanks, summary.PredictableCount);
        AppendRankWindow(sb, "Within 10", summary.WithinTenRanks, summary.PredictableCount);
        AppendRankWindow(sb, "Within 20", summary.WithinTwentyRanks, summary.PredictableCount);
        sb.AppendLine();

        if (notes.Count > 0)
        {
            sb.AppendLine("## Prediction notes");
            sb.AppendLine();
            foreach (var note in notes)
                sb.AppendLine($"- {note}");
            sb.AppendLine();
        }

        sb.AppendLine("## Largest size misses");
        sb.AppendLine();
        sb.AppendLine("| Name | Size Safe | Pred Size GB | Actual Size GB | Abs Error MB | Error % | Groups |");
        sb.AppendLine("|---|---:|---:|---:|---:|---:|---|");
        foreach (var row in rows
                     .Where(x => x.ActualSizeBytes.HasValue)
                     .OrderByDescending(x => Math.Abs((long)x.PredictedSizeBytes - (long)x.ActualSizeBytes!.Value))
                     .Take(50))
        {
            long absBytes = Math.Abs((long)row.PredictedSizeBytes - (long)row.ActualSizeBytes!.Value);
            double pct = row.ActualSizeBytes.Value == 0 ? 0d : absBytes * 100d / row.ActualSizeBytes.Value;
            double mb = absBytes / 1024d / 1024d;
            sb.AppendLine($"| {EscapePipe(HybridBenchmarkRepository.BuildDisplayName(row.Quant))} | {(row.IsSizePredictable ? "yes" : "no")} | {ToGb(row.PredictedSizeBytes)} | {ToGb(row.ActualSizeBytes.Value)} | {mb:0.00} | {pct:0.0000}% | {EscapePipe(BuildEffectiveGroupSummary(row.Config))} |");
        }
        sb.AppendLine();

        sb.AppendLine("## Largest KLD misses");
        sb.AppendLine();
        sb.AppendLine("| Name | Predicted KLD | Actual KLD | Abs Error | Pred Rank | Actual Rank | Shift | Size Pred GB | Size Actual GB | Groups |");
        sb.AppendLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|");

        foreach (var row in rows
                     .Where(IsComparable)
                     .OrderByDescending(x => x.AbsoluteKldError)
                     .ThenByDescending(x => RankDistance(x))
                     .Take(100))
        {
            long shift = RankShift(row);
            sb.AppendLine(
                $"| {EscapePipe(HybridBenchmarkRepository.BuildDisplayName(row.Quant))} | {row.PredictedKld:0.000000} | {row.ActualKld:0.000000} | {row.AbsoluteKldError:0.000000} | " +
                $"{row.PredictedRank} | {row.ActualRank} | {shift:+#;-#;0} | {ToGb(row.PredictedSizeBytes)} | {ToGb(row.ActualSizeBytes ?? 0)} | {EscapePipe(BuildEffectiveGroupSummary(row.Config))} |");
        }

        return sb.ToString();
    }

    private static void PrintSummary(RankSafeValidationSummary summary, string csvPath, string markdownPath, string jsonPath, string mode)
    {
        AnsiConsole.Write(new Rule("[yellow]Prediction Diagnostic[/]") { Justification = Justify.Left });
        AnsiConsole.MarkupLine($"[yellow]Mode:[/] {mode}; subset projection, not production discovery replay.");
        AnsiConsole.MarkupLine($"[green]Rows:[/] [cyan]{summary.PredictableCount:N0}[/] comparable / [cyan]{summary.RowCount:N0}[/] requested");
        AnsiConsole.MarkupLine($"[green]MAE:[/] [cyan]{Display(summary.Mae)}[/]  [green]RMSE:[/] [cyan]{Display(summary.Rmse)}[/]  [green]MaxAbs:[/] [cyan]{Display(summary.MaxAbsoluteError)}[/]");
        AnsiConsole.MarkupLine($"[green]Tie-aware pairwise accuracy (%):[/] [cyan]{Display(summary.PairwiseAccuracyPercent)}[/]  [grey]discordant={summary.DiscordantPairs:N0} tied-pred={summary.TiedPredictedPairs:N0}[/]");
        AnsiConsole.MarkupLine($"[green]CSV:[/] [blue]{Markup.Escape(csvPath)}[/]");
        AnsiConsole.MarkupLine($"[green]Markdown:[/] [blue]{Markup.Escape(markdownPath)}[/]");
        AnsiConsole.MarkupLine($"[green]JSON:[/] [blue]{Markup.Escape(jsonPath)}[/]");
    }

    private static string Display(double? value) => value.HasValue && double.IsFinite(value.Value)
        ? value.Value.ToString("0.000000", CultureInfo.InvariantCulture) : "n/a";

    private static void AppendRankWindow(StringBuilder sb, string label, int count, int total)
    {
        double pct = total == 0 ? 0d : count * 100d / total;
        sb.AppendLine($"| {label} | {count:N0} | {pct:0.00}% |");
    }

    private static string BuildEffectiveGroupSummary(TensorConfig config)
    {
        return string.Join("; ",
            RankSafeKldPredictionService.EnumerateEffectiveBaselines(config)
                .Select(x =>
                {
                    var baseline = BaselineQuants.FromId(x.EffectiveBaselineId);
                    return $"{x.Group.Name}={baseline.Names[0]}";
                }));
    }

    private static ulong RankDistance(RankSafePredictionRow row)
    {
        if (!row.PredictedRank.HasValue || !row.ActualRank.HasValue)
            return 0UL;

        ulong actual = (ulong)Math.Max(0, row.ActualRank.Value);
        return row.PredictedRank.Value >= actual
            ? row.PredictedRank.Value - actual
            : actual - row.PredictedRank.Value;
    }

    private static long RankShift(RankSafePredictionRow row)
    {
        if (!row.PredictedRank.HasValue || !row.ActualRank.HasValue)
            return 0L;

        long predicted = row.PredictedRank.Value > long.MaxValue
            ? long.MaxValue
            : (long)row.PredictedRank.Value;

        return predicted - row.ActualRank.Value;
    }

    private static string Format(double value) =>
        double.IsNaN(value) || double.IsInfinity(value)
            ? ""
            : value.ToString("0.000000########", CultureInfo.InvariantCulture);

    private static string Csv(string value)
    {
        value ??= string.Empty;
        if (!value.Contains(',') && !value.Contains('"') && !value.Contains('\n') && !value.Contains('\r'))
            return value;

        return "\"" + value.Replace("\"", "\"\"") + "\"";
    }

    private static string ToGb(ulong bytes) => (bytes / 1024d / 1024d / 1024d).ToString("0.00", CultureInfo.InvariantCulture);
    private static string EscapePipe(string value) => (value ?? string.Empty).Replace("|", "\\|");
}
