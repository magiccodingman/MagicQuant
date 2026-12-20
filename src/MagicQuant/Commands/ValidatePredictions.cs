using MagicQuant.Helpers;
using System.Text.Json;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB;
using Spectre.Console;

namespace MagicQuant.Commands;

public sealed class ValidatePredictions : ICommand
{
    public async Task Run(List<CliArg> args)
    {
        if (args.Any(a => string.Equals(a.Name, "help", StringComparison.OrdinalIgnoreCase)))
        {
            ShowHelp();
            return;
        }

        string? modelDirRaw = args.FirstOrDefault(a =>
            string.Equals(a.Name, "model-dir", StringComparison.OrdinalIgnoreCase))?.Value;

        modelDirRaw = string.IsNullOrWhiteSpace(modelDirRaw)
            ? Config.Current.Paths.ModelDir
            : modelDirRaw;

        if (string.IsNullOrWhiteSpace(modelDirRaw))
            throw new InvalidOperationException("Missing model directory. Provide --model-dir or set paths.model_dir in YAML.");

        string modelDir = Path.GetFullPath(modelDirRaw);
        if (!Directory.Exists(modelDir))
            throw new DirectoryNotFoundException($"Model directory does not exist: {modelDir}");

        Cache.ModelDirectory = modelDir;
        Cache.ModelMagicQuantDirectory = Path.Combine(modelDir, "MagicQuant");
        ModelRuntimePathService.InitializeForCurrentModel();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await new ExternalBaselineCacheCleanupService().CleanupStaleArtifactsAsync();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await new ScratchStorageService(new ModelArtifactPathService()).CleanupStaleScratchArtifactsAsync();
        Directory.CreateDirectory(Cache.ModelMagicQuantDirectory);

        Cache.CurrentModelId = await MagicQuantModelId.GetRunModelIdAsync(modelDir);
        JsonHelper.DetectAndSetTorchType(Cache.ModelDirectory);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await PredictionDiagnosticContextService.InitializeAsync(MagicQuant.Runtime.RunCancellation.Token);

        ApplyOptionalImatrixContext(args);

        string outputDir = ResolveOutputDirectory(args);
        Directory.CreateDirectory(outputDir);

        var repository = new HybridBenchmarkRepository();
        var effectiveResolver = new EffectiveCandidateStateResolverService(repository);
        var prediction = new RankSafeKldPredictionService(repository, effectiveResolver);
        var validator = new PredictionValidationService(repository, prediction);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        using var evidenceRead = BenchmarkEvidenceService.BeginRecordedDiagnosticRead();
        await validator.ExportAsync(outputDir, MagicQuant.Runtime.RunCancellation.Token, ReadHoldoutKeys(args));
    }

    internal static IReadOnlyCollection<string>? ReadHoldoutKeys(IReadOnlyList<CliArg> args)
    {
        string? path = args.FirstOrDefault(a => string.Equals(a.Name, "prediction-holdout-keys", StringComparison.OrdinalIgnoreCase))?.Value;
        if (string.IsNullOrWhiteSpace(path))
            return null;

        var keys = JsonSerializer.Deserialize<List<string>>(File.ReadAllText(Path.GetFullPath(path)));
        if (keys == null || keys.Count == 0 || keys.Any(string.IsNullOrWhiteSpace))
            throw new InvalidOperationException("--prediction-holdout-keys requires a nonempty JSON array of existing configuration-key strings.");
        return keys.Distinct(StringComparer.Ordinal).ToList();
    }

    private static void ApplyOptionalImatrixContext(IReadOnlyList<CliArg> args)
    {
        string? imatrixPath = args.FirstOrDefault(a => string.Equals(a.Name, "imatrix-path", StringComparison.OrdinalIgnoreCase))?.Value;
        string? imatrixHash = args.FirstOrDefault(a => string.Equals(a.Name, "imatrix-identity-hash", StringComparison.OrdinalIgnoreCase))?.Value;

        if (!string.IsNullOrWhiteSpace(imatrixPath))
        {
            string fullPath = Path.GetFullPath(imatrixPath);
            if (!File.Exists(fullPath))
                throw new FileNotFoundException($"Imatrix path does not exist: {fullPath}");

            Cache.IsImatrixAvailable = true;
            Cache.ActiveImatrixPath = fullPath;
            Cache.ActiveImatrixIdentityHash = null;
            ImatrixIdentityService.EnsureActiveImatrixIdentityHashAsync().GetAwaiter().GetResult();
            AnsiConsole.MarkupLine($"[green]Validation imatrix path:[/] {Markup.Escape(fullPath)}");
            return;
        }

        if (!string.IsNullOrWhiteSpace(imatrixHash))
        {
            Cache.IsImatrixAvailable = true;
            Cache.ActiveImatrixPath = null;
            Cache.ActiveImatrixIdentityHash = imatrixHash.Trim().ToLowerInvariant();
            AnsiConsole.MarkupLine($"[green]Validation imatrix identity:[/] {Markup.Escape(Cache.ActiveImatrixIdentityHash)}");
            return;
        }

        Cache.IsImatrixAvailable = false;
        Cache.ActiveImatrixPath = null;
        Cache.ActiveImatrixIdentityHash = null;

        if (Config.Current.Flags.UseImatrix)
        {
            AnsiConsole.MarkupLine("[yellow]Warning:[/] flags.use_imatrix is true, but validate-predictions was not given --imatrix-path or --imatrix-identity-hash. Strict validation will use the no-imatrix bucket.");
        }
    }

    private static string ResolveOutputDirectory(IReadOnlyList<CliArg> args)
    {
        string? explicitOutput = args.FirstOrDefault(a => string.Equals(a.Name, "output-dir", StringComparison.OrdinalIgnoreCase))?.Value;
        return OutputPathService.PredictionValidation(
            Cache.ModelMagicQuantDirectory!, explicitOutput, Config.OutputDirectory);
    }

    private static void ShowHelp()
    {
        AnsiConsole.MarkupLine("[bold]validate-predictions[/]");
        AnsiConsole.MarkupLine("Exports in-sample reconstruction diagnostics for existing SQLite General truth. This is not production discovery replay.");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[yellow]Required:[/]");
        AnsiConsole.MarkupLine("  --model-dir <path>                  HuggingFace source model directory, or set paths.model_dir in YAML");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[yellow]Optional:[/]");
        AnsiConsole.MarkupLine("  --architecture-family <name>         Must match the model's existing family; uses its matching YAML profile");
        AnsiConsole.MarkupLine("  --imatrix-path <path>                Hash this imatrix and validate that exact bucket");
        AnsiConsole.MarkupLine("  --imatrix-identity-hash <sha256>     Validate an already-known imatrix bucket");
        AnsiConsole.MarkupLine("  --output-dir <path>                  Report output directory");
        AnsiConsole.MarkupLine("  --prediction-holdout-keys <json>    Exclude listed hybrid config keys from coefficient fitting; score only that measured subset");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[grey]Outputs prediction_validation_general.csv, .md and .json, including raw/projected scores and all requested rows.[/]");
        AnsiConsole.MarkupLine("[grey]Holdout mode cannot exclude pure/base-only/isolation feature inputs. It is a coefficient-holdout diagnostic, with subset PAVA and no anomaly or eligibility replay.[/]");
        AnsiConsole.MarkupLine("[grey]Requires existing native GGUF, campaign evidence and matching YAML tensor rules. Restores persisted custom IDs and actual active groups without downloading baselines or running benchmarks.[/]");
    }
}
