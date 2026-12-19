using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Services.Progress;
using MQ.DB;
using MQ.DB.Models;
using Spectre.Console;

namespace MagicQuant.Services;

public sealed class HybridArtifactExportService
{
    private static readonly string[] ModelAdjacentFiles =
    [
        "generation_config.json",
        "config.json",
        "chat_template.jinja",
        "added_tokenizer.json",
        "LICENSE",
        "merges.txt",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json"
    ];

    private readonly QuantizationService _quantizationService;
    private readonly EffectiveCandidateStateResolverService _effectiveResolver;
    private readonly FinalArtifactNamingService _namingService;
    private readonly ModelSidecarArtifactService _sidecarService;

    public HybridArtifactExportService(
        QuantizationService quantizationService,
        EffectiveCandidateStateResolverService effectiveResolver,
        ModelSidecarArtifactService sidecarService)
    {
        _quantizationService = quantizationService;
        _effectiveResolver = effectiveResolver;
        _namingService = new FinalArtifactNamingService();
        _sidecarService = sidecarService;
    }

    internal static List<FinalSelectionRow> ExportQueue(IEnumerable<FinalSelectionRow> selectedRows) =>
        selectedRows
            .Where(x => x.Enabled && !x.Snapshot.IsNativeReference)
            .OrderBy(x => x.Snapshot.Kld)
            .ThenBy(x => x.Snapshot.SizeBytes)
            .ToList();

    public async Task<IReadOnlyList<ExportedArtifactRecord>> ExportAsync(
        IReadOnlyCollection<FinalSelectionRow> selectedRows,
        IReadOnlyCollection<BenchmarkSnapshotRecord> pureBaselineSnapshots,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(Cache.OutputDirectory))
            throw new InvalidOperationException("Cache.OutputDirectory is not set.");

        Directory.CreateDirectory(Cache.OutputDirectory);


        var output = new List<ExportedArtifactRecord>();
        var reservedFileNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var namingContext = _namingService.CreateContext(pureBaselineSnapshots);

        var enabledRows = ExportQueue(selectedRows);

        var localBuilds = new List<(ExportedArtifactRecord Record, HybridQuant Quant, string FullPath, ulong ExpectedBytes)>();

        foreach (var row in enabledRows)
        {
            var snap = row.Snapshot;
            bool exportLocally = WritePreview.Local(snap);
            var name = await PlanNameAsync(row, namingContext, reservedFileNames, ct);
            string provider = ResolveReadmeProviderName(snap, name);

            if (!exportLocally)
            {
                AnsiConsole.MarkupLine($"[grey]Skipping local export for external learned baseline by default:[/] {Markup.Escape(name.DisplayName)} [grey](enable with --export-external-learned-baselines or output.export_external_learned_baselines: true)[/]");

                output.Add(new ExportedArtifactRecord
                {
                    Snapshot = snap,
                    DisplayName = name.DisplayName,
                    ProviderName = provider,
                    BaselineFamily = name.QuantFamilyOrBaseline,
                    IsExternalReference = true,
                    FileName = name.FileName,
                    FullPath = null,
                    DownloadTarget = snap.ExternalRepositoryUrl ?? string.Empty,
                    ExpectedSizeBytes = snap.SizeBytes,
                    EffectiveState = await _effectiveResolver.ResolveAsync(snap.Config, ct)
                });

                continue;
            }

            if (snap.IsExternalPureBaseline && !snap.IsHybrid)
                AnsiConsole.MarkupLine($"[yellow]Local export enabled for external learned baseline:[/] {Markup.Escape(name.DisplayName)}");

            string fullPath = Path.Combine(Cache.OutputDirectory!, name.FileName);
            var record = new ExportedArtifactRecord
            {
                Snapshot = snap,
                DisplayName = name.DisplayName,
                ProviderName = provider,
                BaselineFamily = name.QuantFamilyOrBaseline,
                IsExternalReference = false,
                FileName = name.FileName,
                FullPath = fullPath,
                DownloadTarget = $"./../../resolve/main/{name.FileName}?download=true",
                ExpectedSizeBytes = snap.SizeBytes,
                EffectiveState = await _effectiveResolver.ResolveAsync(snap.Config, ct)
            };

            output.Add(record);
            localBuilds.Add((record, snap.Quant, fullPath, snap.SizeBytes));
        }

        StageProgressTracker? exportProgress = localBuilds.Count > 0
            ? new StageProgressTracker(new StageProgressOptions
            {
                StageName = "Final artifact export",
                Total = localBuilds.Count,
                ShowEta = false,
                MinimumPrintInterval = TimeSpan.FromSeconds(5),
                UnitLabel = "local GGUF outputs built"
            })
            : null;

        // Kick off all exports together. QuantizationService owns the real concurrency gates,
        // so this trusts that service to self-regulate CPU/GPU/process pressure.
        var buildTasks = localBuilds.Select(async item =>
        {
            string fileName = Path.GetFileName(item.FullPath);
            try
            {
                item.Record.SourcePreservationFootprint = await _quantizationService.BuildMeasuredFinalistArtifactAsync(
                    item.Record, item.FullPath, ct);

                ulong actualBytes = File.Exists(item.FullPath) ? (ulong)new FileInfo(item.FullPath).Length : 0UL;
                item.Record.ActualSizeBytes = actualBytes;

                if (actualBytes != item.ExpectedBytes)
                {
                    AnsiConsole.MarkupLine($"[yellow]Export byte validation warning:[/] expected [cyan]{item.ExpectedBytes:N0}[/] but got [cyan]{actualBytes:N0}[/] for {Markup.Escape(fileName)}");
                }

                exportProgress?.ReportFinished(SampleProcessState.Completed, fileName);
            }
            catch
            {
                exportProgress?.ReportFinished(SampleProcessState.Failed, fileName);
                throw;
            }
        });

        await FinishBuildsAsync(buildTasks, Cache.OutputDirectory!, ct);

        // Files outside this approved set must never be included in the new release.
        var approved = localBuilds.Select(item => item.FullPath).ToHashSet(
            OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        foreach (var file in Directory.EnumerateFiles(Cache.OutputDirectory!, "*.gguf"))
            if (!approved.Contains(file))
            {
                // Keep earlier selections recoverable without including them in this release.
                string prior = Path.Combine(Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Cache.OutputDirectory!))!,
                    ".magicquant-prior-exports", Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(prior);
                File.Move(file, Path.Combine(prior, Path.GetFileName(file)));
                AnsiConsole.WriteLine($"Previous export retained outside release at {prior}");
            }

        try
        {
            await CopyModelAdjacentFilesAsync(Cache.OutputDirectory!, ct);
            await CopyImatrixArtifactsAsync(Cache.OutputDirectory!, ct);
            await _sidecarService.CopyMmprojArtifactsAsync(Cache.OutputDirectory!, ct);
        }
        finally
        {
            await CleanExportSidecarsAsync(Cache.OutputDirectory!, ct);
        }

        return output;
    }

    internal async Task<FinalArtifactName> PlanNameAsync(FinalSelectionRow row, FinalArtifactNamingContext namingContext,
        ISet<string> reservedFileNames, CancellationToken ct)
    {
        var snap = row.Snapshot;
        var name = ResolvePlannedOrBuildName(row, snap, namingContext, reservedFileNames);
        string measuredDirectory = new ModelArtifactPathService().GetBenchmarkDir(_quantizationService.GenerateHybridName(snap.Quant));
        string normalizationPath = Path.Combine(measuredDirectory, CalibrationNormalizedRecipe.FileName);
        if (snap.LocalMap == null && File.Exists(normalizationPath))
        {
            var normalization = JsonSerializer.Deserialize<CalibrationNormalizedRecipe>(
                await File.ReadAllTextAsync(normalizationPath, ct));
            if (normalization?.MeasurementIdentity != null && normalization.MeasurementIdentity == snap.EvidenceIdentityHash &&
                normalization.EffectiveTypeMapSha256 is { Length: 64 } typeMap && typeMap.All(Uri.IsHexDigit))
            {
                string suffix = $"-calibration-normalized-{typeMap[..12]}";
                string fileName = name.FileName.Insert(name.FileName.LastIndexOf('-'), suffix);
                if (!reservedFileNames.Add(fileName))
                    throw new InvalidDataException($"Duplicate normalized output name '{fileName}'.");
                name = new FinalArtifactName
                {
                    FileName = fileName,
                    DisplayName = name.DisplayName + " (calibration-normalized)",
                    ShortDisplayName = _namingService.ToShortDisplayName(fileName),
                    ProviderToken = name.ProviderToken,
                    QuantFamilyOrBaseline = normalization.DisplayName,
                };
            }
        }
        return name;
    }

    private FinalArtifactName ResolvePlannedOrBuildName(
        FinalSelectionRow row,
        BenchmarkSnapshotRecord snapshot,
        FinalArtifactNamingContext namingContext,
        ISet<string> reservedFileNames)
    {
        if (!string.IsNullOrWhiteSpace(row.PlannedFileName) &&
            !string.IsNullOrWhiteSpace(row.PlannedDisplayName))
        {
            reservedFileNames.Add(row.PlannedFileName);
            return new FinalArtifactName
            {
                FileName = row.PlannedFileName,
                DisplayName = row.PlannedDisplayName,
                ShortDisplayName = _namingService.ToShortDisplayName(row.PlannedDisplayName),
                ProviderToken = row.PlannedProviderName,
                QuantFamilyOrBaseline = row.PlannedQuantFamily
            };
        }

        return _namingService.BuildName(snapshot, namingContext, reservedFileNames);
    }

    private static string ResolveReadmeProviderName(BenchmarkSnapshotRecord snapshot, FinalArtifactName name)
    {
        if (name.ProviderToken == "Native") return "NVIDIA";
        if (snapshot.IsHybrid)
            return "MagicQuant";

        // The artifact filename may contain MQ-* when MagicQuant rebuilt an external
        // baseline for equal-footing export. The provider remains the upstream source.
        return HybridBenchmarkRepository.ResolveProviderName(snapshot.Quant, exportNaming: false);
    }

    internal static async Task FinishBuildsAsync(IEnumerable<Task> builds, string outputDirectory, CancellationToken ct)
    {
        await Task.WhenAll(builds);
        ct.ThrowIfCancellationRequested();
        // Do not touch the prior release on build failure. Retain metadata across later
        // generator failures by renaming on the same volume. Never copy model payloads.
        string backup = Path.Combine(Directory.GetParent(Path.TrimEndingDirectorySeparator(outputDirectory))!.FullName,
            ".magicquant-prior-exports", Guid.NewGuid().ToString("N"));
        void Retain(string path)
        {
            string target = Path.Combine(backup, Path.GetRelativePath(outputDirectory, path));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            if (Directory.Exists(path)) Directory.Move(path, target);
            else File.Move(path, target);
        }

        foreach (string path in Directory.GetFileSystemEntries(outputDirectory))
        {
            string name = Path.GetFileName(path);
            if (name == "magicquant-manifest" && Directory.Exists(path))
            {
                foreach (string child in Directory.GetFileSystemEntries(path))
                {
                    string file = Path.GetFileName(child);
                    if (file == MeasuredSelectionCheckpoint.FileName ||
                        (Config.Current.Discovery.DiagnoseStandaloneFinalists && file == StandaloneFinalistReconciliation.ReportFileName) ||
                        (Config.AnomalyDetection.Enabled && file == "magicquant.anomaly-selection-reconciliation.json"))
                        continue;
                    Retain(child);
                }
            }
            else if (!name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) &&
                !name.Contains(".gguf.", StringComparison.OrdinalIgnoreCase))
                Retain(path);
        }
        if (Directory.Exists(backup)) AnsiConsole.WriteLine($"Previous release metadata retained at {backup}");
    }

    private static async Task CleanExportSidecarsAsync(string outputDirectory, CancellationToken ct)
    {
        string[] patterns =
        [
            "*.success.json",
            "*.quantize.log",
            "*.convert.log",
            "imatrix.success.json",
            "imatrix.metadata.json",
            "imatrix.build.log"
        ];

        foreach (var pattern in patterns)
        {
            foreach (var file in Directory.EnumerateFiles(outputDirectory, pattern, SearchOption.TopDirectoryOnly))
            {
                ct.ThrowIfCancellationRequested();
                await HardDeleteHelper.DeleteFileIfExistsAsync(file);
            }
        }
    }

    private static async Task CopyModelAdjacentFilesAsync(string outputDirectory, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(Cache.ModelDirectory))
            return;

        foreach (var fileName in ModelAdjacentFiles)
        {
            string source = Path.Combine(Cache.ModelDirectory!, fileName);
            string target = Path.Combine(outputDirectory, fileName);

            if (!File.Exists(source))
            {
                AnsiConsole.MarkupLine($"[grey]Optional model-adjacent file missing:[/] {Markup.Escape(fileName)}");
                continue;
            }

            File.Copy(source, target, overwrite: true);
            await Task.Yield();
            AnsiConsole.MarkupLine($"[green]Copied model-adjacent file:[/] {Markup.Escape(fileName)}");
        }
    }

    private static Task CopyImatrixArtifactsAsync(string outputDirectory, CancellationToken ct)
    {
        if (!Cache.IsImatrixAvailable || string.IsNullOrWhiteSpace(Cache.ActiveImatrixPath))
            return Task.CompletedTask;

        string source = Cache.ActiveImatrixPath!;
        string target = Path.Combine(outputDirectory, "imatrix.dat");
        File.Copy(source, target, overwrite: true);
        AnsiConsole.MarkupLine($"[green]Copied imatrix artifact:[/] {Markup.Escape(target)}");
        return Task.CompletedTask;
    }

}
