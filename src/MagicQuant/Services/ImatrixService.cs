using System.Security.Cryptography;
using System.Text.Json;
using System.Text;
using System.Text.RegularExpressions;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MQ.DB;
using MQ.DB.Models;
using Spectre.Console;

namespace MagicQuant.Services;

public sealed class ImatrixService
{
    internal static void ValidateRequiredCoverage(GgufTensorReadResult metadata, int chunkCount, int chunkSize)
    {
        if (metadata.ImatrixChunkCount != chunkCount || metadata.ImatrixChunkSize != chunkSize)
            throw new InvalidDataException(
                $"Calibration requires {chunkCount} chunks of {chunkSize} tokens. " +
                $"The existing imatrix reports {metadata.ImatrixChunkCount?.ToString() ?? "unknown"} chunks " +
                $"of {metadata.ImatrixChunkSize?.ToString() ?? "unknown"} tokens.");
    }

    internal static async Task ValidateRequiredExistingAsync(ImatrixEnsureResult result, PythonManager python,
        CancellationToken ct)
    {
        var settings = Config.Current.Imatrix;
        if (settings.RequiredExistingSha256 is not string expected)
            return;

        QualifiedCandidateSampleService.VerifyExpectedImatrix(expected, Cache.ActiveImatrixIdentityHash);
        if (settings.RequiredExistingChunkCount is int chunkCount && settings.RequiredExistingChunkSize is int chunkSize)
        {
            string path = result.CanonicalImatrixPath
                ?? throw new InvalidDataException("Calibration coverage requires an existing GGUF imatrix.");
            var metadata = await new GgufMetadataReader(python).ReadAsync(path, Path.GetDirectoryName(path)!,
                ct: ct, fingerprintProtectedPayloads: false);
            ValidateRequiredCoverage(metadata, chunkCount, chunkSize);
        }
    }

    private readonly JsonSerializerOptions _json = new()
    {
        WriteIndented = true
    };

    public async Task<ImatrixEnsureResult> EnsureImatrixAsync(ImatrixRequest request, CancellationToken ct = default, bool reuseOnly = false)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        AnsiConsole.MarkupLine("[grey]Imatrix: starting ensure flow...[/]");

        if (!request.UseImatrix)
        {
            AnsiConsole.MarkupLine("[grey]Imatrix: disabled by --use-imatrix flag (false).[/]");
            Cache.IsImatrixAvailable = false;
            Cache.ActiveImatrixPath = null;
            Cache.ActiveImatrixIdentityHash = null;
            RuntimeSearchSpace.SetImatrixAvailability(false);
            return new ImatrixEnsureResult { Enabled = false, Available = false };
        }

        ValidateRequest(request, out var sourceKind, out var sourceIdentity);
        if (Config.Current.Imatrix.RequiredExistingPath is string pinnedPath)
        {
            if (!reuseOnly || request.ForceRebuild || Config.Current.Imatrix.RequiredExistingSha256 is not string expected)
                throw new InvalidOperationException("An explicitly pinned imatrix requires reuse-only calibration and a SHA-256.");
            string path = PathSafety.ResolveFilePath(pinnedPath);
            string digest = await BenchmarkEvidenceService.HashGraphInputAsync(path, ct);
            QualifiedCandidateSampleService.VerifyExpectedImatrix(expected, digest);
            Cache.IsImatrixAvailable = true;
            Cache.ActiveImatrixPath = path;
            Cache.ActiveImatrixIdentityHash = digest;
            RuntimeSearchSpace.SetImatrixAvailability(true);
            AnsiConsole.MarkupLine("[green]Imatrix: ready (verified pinned artifact).[/]");
            return new ImatrixEnsureResult
            {
                Enabled = true,
                Available = true,
                Rebuilt = false,
                CanonicalImatrixPath = path,
                SourceKind = sourceKind
            };
        }

        var execution = Config.Current.Imatrix.Execution;
        var checkpoint = Config.Current.Imatrix.Checkpoint;
        var executionOptions = GetExecutionOptions(execution, checkpoint, sourceKind);
        string? executionIdentity = execution == null && checkpoint == null
            ? null
            : HashText(JsonSerializer.Serialize(new { execution, checkpoint }));
        string? localDatasetHash = sourceKind == ImatrixSourceKind.LocalDatasetFile
            ? await ComputeSha256Async(request.LocalDatasetFile!, ct)
            : null;
        AnsiConsole.MarkupLine(
            $"[grey]Imatrix: validated source mode:[/] [cyan]{Markup.Escape(ToSidecarSourceKind(sourceKind))}[/]");

        string imatrixDir = Path.Combine(request.MagicQuantDirectory, "imatrix");
        Directory.CreateDirectory(imatrixDir);
        AnsiConsole.MarkupLine($"[grey]Imatrix: using directory:[/] [cyan]{Markup.Escape(imatrixDir)}[/]");

        string datPath = Path.Combine(imatrixDir, "imatrix.dat");
        string successPath = Path.Combine(imatrixDir, "imatrix.success.json");
        string metadataPath = Path.Combine(imatrixDir, "imatrix.metadata.json");
        string buildLogPath = Path.Combine(imatrixDir, "imatrix.build.log");

        // Protect dataset export, checkpoint recovery and canonical publication as one writer.
        using var writerLock = new FileStream(Path.Combine(imatrixDir, "calibration-writer.lock"), FileMode.OpenOrCreate,
            FileAccess.ReadWrite, FileShare.None);

        if (request.ForceRebuild)
        {
            if (reuseOnly)
                throw new InvalidOperationException("This run requires an existing compatible imatrix.");
            AnsiConsole.MarkupLine("[yellow]Imatrix: force rebuild enabled, cleaning prior canonical artifacts...[/]");
            await CleanupArtifactsAsync(datPath, successPath, metadataPath, buildLogPath);
        }

        bool shouldRebuild = await ShouldRebuildAsync(request, sourceKind, localDatasetHash, executionIdentity, datPath, successPath, metadataPath);

        if (shouldRebuild)
        {
            if (reuseOnly)
                throw new InvalidOperationException("This run requires an existing compatible imatrix.");
            AnsiConsole.MarkupLine("[grey]Imatrix: canonical artifacts missing/stale/mismatched; rebuilding now...[/]");
            await CleanupArtifactsAsync(datPath, successPath, metadataPath, buildLogPath);
            await AcquireImatrixAsync(request, sourceKind, sourceIdentity, localDatasetHash, executionIdentity,
                executionOptions, checkpoint, datPath, metadataPath, successPath, buildLogPath, ct);

            Cache.IsImatrixAvailable = true;
            Cache.ActiveImatrixPath = datPath;
            Cache.ActiveImatrixIdentityHash = await ComputeSha256Async(datPath, ct);
            RuntimeSearchSpace.SetImatrixAvailability(true);
            AnsiConsole.MarkupLine($"[green]Imatrix: ready (rebuilt).[/] [grey]{Markup.Escape(datPath)}[/]");

            return new ImatrixEnsureResult
            {
                Enabled = true,
                Available = true,
                Rebuilt = true,
                CanonicalImatrixPath = datPath,
                SourceKind = sourceKind
            };
        }

        Cache.IsImatrixAvailable = true;
        Cache.ActiveImatrixPath = datPath;
        Cache.ActiveImatrixIdentityHash = await ComputeSha256Async(datPath, ct);
        RuntimeSearchSpace.SetImatrixAvailability(true);
        AnsiConsole.MarkupLine($"[green]Imatrix: ready (reused existing trusted artifact).[/] [grey]{Markup.Escape(datPath)}[/]");

        return new ImatrixEnsureResult
        {
            Enabled = true,
            Available = true,
            Rebuilt = false,
            CanonicalImatrixPath = datPath,
            SourceKind = sourceKind
        };
    }

    public bool ShouldUseImatrixForQuant(HybridQuant quant)
    {
        if (!Cache.UseImatrix || !Cache.IsImatrixAvailable || string.IsNullOrWhiteSpace(Cache.ActiveImatrixPath))
            return false;

        if (quant.BaseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId)
            return false;

        var baseScheme = quant.BaseQuant.DefaultTensorScheme;
        if (baseScheme != null && TensorWeightScheme.IsNativePrecisionScheme(baseScheme))
            return false;

        return true;
    }

    internal string GetActiveImatrixPath()
    {
        if (Cache.ActiveImatrixPath is not { Length: > 0 } path || !File.Exists(path))
            throw new InvalidOperationException("The active quantizer calibration file is missing.");
        return path;
    }

    private static void ValidateRequest(ImatrixRequest request, out ImatrixSourceKind sourceKind, out string sourceIdentity)
    {
        int activeModes = 0;

        bool urlMode = !string.IsNullOrWhiteSpace(request.ImatrixUrl);
        bool hfMode = !string.IsNullOrWhiteSpace(request.DatasetRepo);
        bool localMode = !string.IsNullOrWhiteSpace(request.LocalDatasetFile);

        if (urlMode) activeModes++;
        if (hfMode) activeModes++;
        if (localMode) activeModes++;

        if (activeModes != 1)
        {
            throw new InvalidOperationException(
                "When --use-imatrix is true, exactly one source mode must be provided: --imatrix-url OR --imatrix-dataset-repo OR --imatrix-dataset-local-file.");
        }

        if (urlMode)
        {
            if (!Uri.TryCreate(request.ImatrixUrl, UriKind.Absolute, out var parsed) ||
                (parsed.Scheme != Uri.UriSchemeHttps && parsed.Scheme != Uri.UriSchemeHttp))
            {
                throw new InvalidOperationException("--imatrix-url must be a valid http/https URL.");
            }

            sourceKind = ImatrixSourceKind.Https;
            sourceIdentity = request.ImatrixUrl!;
            return;
        }

        if (hfMode)
        {
            if (string.IsNullOrWhiteSpace(request.DatasetSplit))
                throw new InvalidOperationException("--imatrix-dataset-split is required with --imatrix-dataset-repo.");

            sourceKind = ImatrixSourceKind.HfDataset;
            sourceIdentity = $"{request.DatasetRepo}:{request.DatasetConfig ?? "default"}:{request.DatasetSplit}";
            return;
        }

        if (string.IsNullOrWhiteSpace(request.LocalDatasetFile))
            throw new InvalidOperationException("--imatrix-dataset-local-file cannot be empty.");

        string ext = Path.GetExtension(request.LocalDatasetFile).ToLowerInvariant();
        if (ext is not ".json" and not ".jsonl")
        {
            throw new InvalidOperationException(
                $"Local dataset file mode supports only .json/.jsonl in MVP. Got '{ext}'. If this is a YAML recipe, add explicit recipe parsing support or use a raw JSON/JSONL corpus file.");
        }

        sourceKind = ImatrixSourceKind.LocalDatasetFile;
        sourceIdentity = Path.GetFullPath(request.LocalDatasetFile);
    }

    private async Task<bool> ShouldRebuildAsync(
        ImatrixRequest request,
        ImatrixSourceKind sourceKind,
        string? localDatasetHash,
        string? executionIdentity,
        string datPath,
        string successPath,
        string metadataPath)
    {
        bool hasDat = File.Exists(datPath);
        bool hasSuccess = File.Exists(successPath);

        if (hasDat && !hasSuccess)
            return true;

        if (!hasDat && hasSuccess)
            return true;

        if (!hasDat || !hasSuccess || !File.Exists(metadataPath))
            return true;

        var metadata = JsonSerializer.Deserialize<ImatrixMetadataSidecar>(await File.ReadAllTextAsync(metadataPath), _json);
        if (metadata == null)
            return true;

        return metadata.ExecutionSettingsIdentity != executionIdentity ||
               !MetadataMatchesRequest(metadata, request, sourceKind, localDatasetHash);
    }

    internal static bool MetadataMatchesRequest(ImatrixMetadataSidecar metadata, ImatrixRequest request,
        ImatrixSourceKind sourceKind, string? localDatasetHash)
    {
        if (!string.Equals(metadata.SourceKind, ToSidecarSourceKind(sourceKind), StringComparison.OrdinalIgnoreCase))
            return false;

        string effectiveSplit = GetEffectiveSplitForMetadata(request, sourceKind);

        return sourceKind switch
        {
            ImatrixSourceKind.Https => string.Equals(metadata.OriginalUrl, request.ImatrixUrl, StringComparison.Ordinal),
            ImatrixSourceKind.HfDataset =>
                string.Equals(metadata.DatasetRepo, request.DatasetRepo, StringComparison.Ordinal) &&
                string.Equals(metadata.DatasetConfig, request.DatasetConfig, StringComparison.Ordinal) &&
                string.Equals(metadata.DatasetSplit, effectiveSplit, StringComparison.Ordinal),
            ImatrixSourceKind.LocalDatasetFile =>
                string.Equals(metadata.LocalDatasetFile, Path.GetFullPath(request.LocalDatasetFile!), StringComparison.Ordinal) &&
                string.Equals(metadata.DatasetSplit, effectiveSplit, StringComparison.Ordinal) &&
                localDatasetHash != null &&
                string.Equals(metadata.LocalDatasetSha256, localDatasetHash, StringComparison.Ordinal),
            _ => false
        };
    }

    private async Task AcquireImatrixAsync(
        ImatrixRequest request,
        ImatrixSourceKind sourceKind,
        string sourceIdentity,
        string? localDatasetHash,
        string? executionIdentity,
        ImatrixExecutionOptions executionOptions,
        RuntimeImatrixCheckpointConfig? checkpoint,
        string datPath,
        string metadataPath,
        string successPath,
        string buildLogPath,
        CancellationToken ct)
    {
        AnsiConsole.MarkupLine(
            $"[grey]Imatrix: acquiring from source:[/] [cyan]{Markup.Escape(ToSidecarSourceKind(sourceKind))}[/]");
        string effectiveSplit = GetEffectiveSplitForMetadata(request, sourceKind);
        ImatrixBuildProvenance? buildProvenance = null;

        switch (sourceKind)
        {
            case ImatrixSourceKind.Https:
                await AcquireFromHttpsAsync(request, datPath, buildLogPath, ct);
                break;
            case ImatrixSourceKind.LocalDatasetFile:
                buildProvenance = await BuildFromLocalDatasetAsync(request, datPath, buildLogPath, executionOptions, checkpoint, ct);
                if (await ComputeSha256Async(request.LocalDatasetFile!, ct) != localDatasetHash)
                    throw new IOException("The local calibration dataset changed during imatrix generation. Retry with a stable input file.");
                break;
            case ImatrixSourceKind.HfDataset:
                buildProvenance = await BuildFromHfDatasetAsync(request, datPath, buildLogPath, executionOptions, checkpoint, ct);
                break;
            default:
                throw new InvalidOperationException($"Unknown imatrix source kind '{sourceKind}'.");
        }

        var metadata = new ImatrixMetadataSidecar
        {
            SourceKind = ToSidecarSourceKind(sourceKind),
            OriginalUrl = request.ImatrixUrl,
            OriginalDownloadName = request.ImatrixUrl == null ? null : Path.GetFileName(new Uri(request.ImatrixUrl).AbsolutePath),
            DatasetRepo = request.DatasetRepo,
            DatasetConfig = request.DatasetConfig,
            DatasetSplit = effectiveSplit,
            LocalDatasetFile = string.IsNullOrWhiteSpace(request.LocalDatasetFile) ? null : Path.GetFullPath(request.LocalDatasetFile),
            LocalDatasetSha256 = localDatasetHash,
            ExecutionSettingsIdentity = executionIdentity,
            BuildProvenance = buildProvenance
        };

        var fileInfo = new FileInfo(datPath);
        if (!fileInfo.Exists || fileInfo.Length == 0)
            throw new InvalidOperationException("Imatrix acquisition completed but canonical imatrix.dat is missing or empty.");

        var success = new ImatrixSuccessSidecar
        {
            CompletedUtc = DateTime.UtcNow,
            CanonicalPath = datPath,
            SourceKind = ToSidecarSourceKind(sourceKind),
            SourceIdentity = sourceIdentity,
            Split = effectiveSplit,
            Config = request.DatasetConfig,
            Sha256 = await ComputeSha256Async(datPath, ct),
            FileSizeBytes = fileInfo.Length
        };

        await WriteAtomicTextAsync(metadataPath, JsonSerializer.Serialize(metadata, _json), ct);
        await WriteAtomicTextAsync(successPath, JsonSerializer.Serialize(success, _json), ct);
        if (checkpoint != null)
        {
            string directory = Path.GetDirectoryName(datPath)!;
            DurablePublication.SyncDirectory(directory);
            CleanupPublishedCheckpoint(directory);
        }
    }

    private static async Task CleanupArtifactsAsync(params string[] paths)
    {
        foreach (var path in paths)
        {
            if (File.Exists(path))
                await HardDeleteHelper.DeleteFileIfExistsAsync(path);
        }
    }

    private static string ToSidecarSourceKind(ImatrixSourceKind kind) => kind switch
    {
        ImatrixSourceKind.Https => "https",
        ImatrixSourceKind.HfDataset => "hf_dataset",
        ImatrixSourceKind.LocalDatasetFile => "local_dataset_file",
        _ => "unknown"
    };

    private static string GetEffectiveSplitForMetadata(ImatrixRequest request, ImatrixSourceKind sourceKind)
    {
        if (sourceKind == ImatrixSourceKind.LocalDatasetFile)
            return string.IsNullOrWhiteSpace(request.DatasetSplit) ? "<fallback-recursive>" : request.DatasetSplit.Trim();

        return request.DatasetSplit ?? string.Empty;
    }

    private static async Task<string> ComputeSha256Async(string path, CancellationToken ct)
    {
        await using var stream = File.OpenRead(path);
        var hash = await SHA256.HashDataAsync(stream, ct);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static async Task AcquireFromHttpsAsync(ImatrixRequest request, string datPath, string buildLogPath, CancellationToken ct)
    {
        string tempPath = datPath + ".source.tmp";
        AnsiConsole.MarkupLine($"[grey]Imatrix: downloading from URL:[/] [cyan]{Markup.Escape(request.ImatrixUrl ?? string.Empty)}[/]");

        using var client = new HttpClient();
        await using (var sourceStream = await client.GetStreamAsync(request.ImatrixUrl!, ct))
        await using (var destinationStream = File.Create(tempPath))
        {
            await sourceStream.CopyToAsync(destinationStream, ct);
        }

        var tempInfo = new FileInfo(tempPath);
        if (!tempInfo.Exists || tempInfo.Length == 0)
            throw new InvalidOperationException("Downloaded imatrix file is empty.");

        if (File.Exists(datPath))
            File.Delete(datPath);

        File.Move(tempPath, datPath);
        await File.WriteAllTextAsync(buildLogPath, $"Downloaded from {request.ImatrixUrl} at {DateTime.UtcNow:O}{Environment.NewLine}", ct);

        AnsiConsole.MarkupLine($"[green]Imatrix downloaded and normalized:[/] {Markup.Escape(datPath)}");
    }

    private async Task<ImatrixBuildProvenance?> BuildFromLocalDatasetAsync(ImatrixRequest request, string datPath,
        string buildLogPath, ImatrixExecutionOptions options, RuntimeImatrixCheckpointConfig? checkpoint, CancellationToken ct)
    {
        string datasetPath = Path.GetFullPath(request.LocalDatasetFile!);
        if (!File.Exists(datasetPath))
            throw new FileNotFoundException($"Local dataset file not found: {datasetPath}");

        AnsiConsole.MarkupLine($"[grey]Imatrix: building from local dataset file:[/] [cyan]{Markup.Escape(datasetPath)}[/]");
        string exportedCorpusPath = Path.Combine(Path.GetDirectoryName(datPath)!, "local-dataset.export.txt");
        string? splitPropertyPath = string.IsNullOrWhiteSpace(request.DatasetSplit) ? null : request.DatasetSplit!.Trim();

        if (splitPropertyPath != null)
        {
            AnsiConsole.MarkupLine(
                $"[grey]Imatrix: local dataset split/property =[/] [cyan]{Markup.Escape(splitPropertyPath)}[/]");
            AnsiConsole.MarkupLine(
                $"[grey]Imatrix: extracting property/path[/] [cyan]{Markup.Escape(splitPropertyPath)}[/] [grey]from local JSON rows.[/]");
        }
        else
        {
            AnsiConsole.MarkupLine(
                "[yellow]Imatrix warning:[/] no local split/property provided; using explicit fallback recursive text extraction mode.");
        }

        var exportSummary = await ExportLocalDatasetToCorpusAsync(
            datasetPath,
            exportedCorpusPath,
            splitPropertyPath,
            buildLogPath,
            ct);

        if (exportSummary.StructuredRows > 0)
        {
            AnsiConsole.MarkupLine(
                $"[yellow]Imatrix warning:[/] input appears to be structured JSON rows " +
                $"([cyan]{exportSummary.StructuredRows}[/]/[cyan]{exportSummary.TotalRows}[/]). " +
                "Flattening extracted text into temporary corpus before llama-imatrix.");
        }

        AnsiConsole.MarkupLine(
            $"[grey]Imatrix: local dataset export complete.[/] rows=[cyan]{exportSummary.TotalRows}[/], " +
            $"structured=[cyan]{exportSummary.StructuredRows}[/], missing_split=[cyan]{exportSummary.RowsMissingSplitProperty}[/], " +
            $"extracted_text_blocks=[cyan]{exportSummary.ExtractedTextBlocks}[/], " +
            $"corpus=[cyan]{Markup.Escape(exportedCorpusPath)}[/]");

        return await BuildImatrixFromDatasetTextAsync(exportedCorpusPath, datPath, buildLogPath, options, checkpoint, ct);
    }

    private async Task<ImatrixBuildProvenance?> BuildFromHfDatasetAsync(ImatrixRequest request, string datPath,
        string buildLogPath, ImatrixExecutionOptions options, RuntimeImatrixCheckpointConfig? checkpoint, CancellationToken ct)
    {
        string tempJsonl = Path.Combine(Path.GetDirectoryName(datPath)!, "hf-dataset.export.jsonl");
        string python = ResolvePythonExecutableOrThrow();
        string scriptPath = Path.Combine(Path.GetDirectoryName(datPath)!, "build_hf_imatrix_dataset.py");
        AnsiConsole.MarkupLine(
            $"[grey]Imatrix: exporting Hugging Face dataset[/] [cyan]{Markup.Escape(request.DatasetRepo ?? string.Empty)}[/]" +
            $"[grey] split=[/][cyan]{Markup.Escape(request.DatasetSplit ?? string.Empty)}[/]");

        string script = """
import json
from datasets import load_dataset
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--repo', required=True)
parser.add_argument('--split', required=True)
parser.add_argument('--config', required=False)
parser.add_argument('--out', required=True)
args = parser.parse_args()

if args.config:
    ds = load_dataset(args.repo, args.config, split=args.split)
else:
    ds = load_dataset(args.repo, split=args.split)

with open(args.out, 'w', encoding='utf-8') as f:
    for row in ds:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
""";

        await File.WriteAllTextAsync(scriptPath, script, ct);

        var psi = new System.Diagnostics.ProcessStartInfo
        {
            FileName = python,
            Arguments =
                $"\"{scriptPath}\" --repo \"{request.DatasetRepo}\" --split \"{request.DatasetSplit}\" " +
                (string.IsNullOrWhiteSpace(request.DatasetConfig) ? string.Empty : $"--config \"{request.DatasetConfig}\" ") +
                $"--out \"{tempJsonl}\"",
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            UseShellExecute = false
        };

        using var p = System.Diagnostics.Process.Start(psi)
                      ?? throw new InvalidOperationException("Failed to start Python process for HF dataset export.");

        string stdout = await p.StandardOutput.ReadToEndAsync();
        string stderr = await p.StandardError.ReadToEndAsync();
        await p.WaitForExitAsync(ct);

        await File.WriteAllTextAsync(buildLogPath, stdout + Environment.NewLine + stderr, ct);

        if (p.ExitCode != 0)
            throw new InvalidOperationException("Failed to export HF dataset for imatrix generation. See imatrix.build.log.");

        return await BuildImatrixFromDatasetTextAsync(tempJsonl, datPath, buildLogPath, options, checkpoint, ct);
    }

    private const string CheckpointIntervalVariable = "MQ_IMATRIX_CHECKPOINT_INTERVAL";
    private const string CheckpointIdentityVariable = "MQ_IMATRIX_CHECKPOINT_IDENTITY";
    private const string CheckpointKeepVariable = "MQ_IMATRIX_CHECKPOINT_KEEP";
    private const int RetainedCheckpoints = 2;

    internal sealed record ImatrixExecutionOptions(
        string[] Arguments,
        Dictionary<string, string> Environment,
        string? PacedReadLibrary,
        int? PacedReadMib,
        TimeSpan MaximumRuntime,
        bool RecordProvenance);

    private sealed record ImatrixCheckpointIdentity(
        string ModelSha256, string CorpusSha256, string BinarySha256, string RuntimeReceiptSha256,
        Dictionary<string, string> RuntimeDependencySha256,
        string[] Arguments, Dictionary<string, string> EnvironmentSha256,
        string HardwareIdentitySha256, string? PacedReadLibrarySha256, int IntervalChunks);

    private sealed record ImatrixCheckpointSnapshot(string Path, int CompletedChunks, int ChunkSize, string Sha256);

    private static string HashText(string value) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(value)));

    private static async Task<string> ComputeModelSha256Async(string modelPath, CancellationToken ct)
    {
        var split = Regex.Match(modelPath, @"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", RegexOptions.CultureInvariant);
        if (!split.Success) return await ComputeSha256Async(modelPath, ct);
        int number = int.Parse(split.Groups[2].Value, CultureInfo.InvariantCulture);
        int total = int.Parse(split.Groups[3].Value, CultureInfo.InvariantCulture);
        if (number != 1 || total < 2)
            throw new InvalidDataException("Calibration requires the first shard of a split GGUF.");
        var hashes = new string[total];
        for (int i = 0; i < total; i++)
        {
            string suffix = (i + 1).ToString("D5", CultureInfo.InvariantCulture);
            string part = $"{split.Groups[1].Value}-{suffix}-of-{split.Groups[3].Value}{split.Groups[4].Value}";
            hashes[i] = await ComputeSha256Async(part, ct);
        }
        return HashText(string.Join('\n', hashes));
    }

    private static async Task<Dictionary<string, string>> ReadRuntimeDependencyHashesAsync(string llamaBin, CancellationToken ct)
    {
        var hashes = new Dictionary<string, string>(StringComparer.Ordinal);
        var targets = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(llamaBin).Order(StringComparer.Ordinal))
        {
            string name = Path.GetFileName(path);
            if (!Regex.IsMatch(name, @"^(?:lib)?(?:llama|ggml)[\w.-]*\.(?:so(?:\.[0-9.]+)?|dll|dylib)$",
                    RegexOptions.CultureInvariant | RegexOptions.IgnoreCase)) continue;
            string target = File.ResolveLinkTarget(path, returnFinalTarget: true)?.FullName ?? path;
            if (!targets.TryGetValue(target, out var hash))
                targets[target] = hash = await ComputeSha256Async(target, ct);
            hashes[name] = hash;
        }
        return hashes;
    }

    internal static void ValidateExecutionConfiguration(RuntimeImatrixConfig imatrix)
    {
        var sourceKind = string.IsNullOrWhiteSpace(imatrix.ImatrixUrl)
            ? ImatrixSourceKind.LocalDatasetFile : ImatrixSourceKind.Https;
        _ = GetExecutionOptions(imatrix.Execution, imatrix.Checkpoint, sourceKind);
    }

    internal static ImatrixExecutionOptions GetExecutionOptions(
        RuntimeImatrixExecutionConfig? execution, RuntimeImatrixCheckpointConfig? checkpoint, ImatrixSourceKind sourceKind)
    {
        if ((execution != null || checkpoint != null) && sourceKind == ImatrixSourceKind.Https)
            throw new InvalidOperationException("Imatrix execution and checkpoint settings require a dataset-based build.");
        if (checkpoint is { IntervalChunks: <= 0 })
            throw new InvalidOperationException("imatrix.checkpoint.interval_chunks must be positive.");
        if (checkpoint != null && !OperatingSystem.IsLinux())
            throw new PlatformNotSupportedException("Durable imatrix checkpointing requires Linux.");
        if (checkpoint?.Resume == true && execution?.Fit == "on")
            throw new InvalidOperationException("Resumable imatrix checkpointing requires fit: off to keep placement stable across restarts.");
        if (checkpoint?.Resume == true && execution?.GpuLayers is not >= 0)
            throw new InvalidOperationException("Resumable imatrix checkpointing requires an explicit imatrix.execution.gpu_layers, including 0 for CPU.");
        if (execution == null)
            return new([], new(StringComparer.Ordinal), null, null, TimeSpan.FromHours(168), checkpoint != null);

        bool constrained = execution.Profile == "memory_constrained";
        if (execution.Profile is not null && !constrained)
            throw new InvalidOperationException("imatrix.execution.profile must be memory_constrained when specified.");

        var args = new List<string>();
        var environment = new Dictionary<string, string>(StringComparer.Ordinal);
        void AddNumber(string flag, int? value, int minimum)
        {
            if (value == null) return;
            if (value < minimum) throw new InvalidOperationException($"Imatrix {flag} must be at least {minimum}.");
            args.AddRange([flag, value.Value.ToString(CultureInfo.InvariantCulture)]);
        }

        void AddChoice(string flag, string? value, params string[] choices)
        {
            if (value == null) return;
            if (!choices.Contains(value, StringComparer.Ordinal))
                throw new InvalidOperationException($"Invalid imatrix {flag}: '{value}'.");
            args.AddRange([flag, value]);
        }

        AddNumber("--ctx-size", execution.ContextSize, 1);
        AddNumber("--threads", execution.Threads, 1);
        AddNumber("--batch-size", execution.BatchSize, 1);
        AddNumber("--ubatch-size", execution.MicroBatchSize, 1);
        if (execution.BatchSize is int batch && execution.MicroBatchSize is int microBatch && microBatch > batch)
            throw new InvalidOperationException("Imatrix micro_batch_size cannot exceed batch_size.");
        if (execution.ContextSize is int context && execution.BatchSize is int contextBatch && contextBatch % context != 0 && contextBatch > context)
            throw new InvalidOperationException("An imatrix batch_size larger than context_size must be a multiple of context_size.");
        AddNumber("--n-gpu-layers", execution.GpuLayers, 0);
        if (execution.ExtraTensorNames is { Count: > 0 } extraTensorNames)
        {
            if (extraTensorNames.Any(name => string.IsNullOrEmpty(name) ||
                    !Regex.IsMatch(name, @"\A[A-Za-z0-9_.-]+\z", RegexOptions.CultureInvariant)) ||
                extraTensorNames.Distinct(StringComparer.Ordinal).Count() != extraTensorNames.Count)
                throw new InvalidOperationException("Imatrix extra_tensor_names requires unique exact GGUF tensor names.");
            args.AddRange(["--collect-tensors", string.Join(',', extraTensorNames.Order(StringComparer.Ordinal))]);
        }
        if (execution.Devices is { Count: > 0 } devices)
        {
            if (devices.Any(device => string.IsNullOrWhiteSpace(device) || device.Any(c => char.IsWhiteSpace(c) || c == ',')) ||
                devices.Count != devices.Distinct(StringComparer.Ordinal).Count() ||
                (devices.Count != 1 && devices.Contains("none", StringComparer.Ordinal)))
                throw new InvalidOperationException("imatrix.execution.devices requires distinct llama.cpp device names or a single none entry.");
            args.AddRange(["--device", string.Join(',', devices)]);
        }
        AddChoice("--split-mode", execution.SplitMode, "none", "layer", "row", "tensor");
        if (execution.TensorSplit is string tensorSplit)
        {
            var components = tensorSplit.Split(',');
            var weights = components.Select(value => double.TryParse(value, NumberStyles.Float,
                CultureInfo.InvariantCulture, out double n) ? n : double.NaN).ToArray();
            if (weights.Any(n => !double.IsFinite(n) || n < 0) || weights.All(n => n == 0))
                throw new InvalidOperationException("imatrix.execution.tensor_split requires comma-separated nonnegative weights with a positive total.");
            args.AddRange(["--tensor-split", tensorSplit]);
        }
        if (execution.CpuMoe == true) args.Add("--cpu-moe");
        else if (execution.CpuMoe == false) environment["LLAMA_ARG_CPU_MOE"] = "0";
        string? loadMode = execution.LoadMode ?? (constrained ? "dio" : null);
        AddChoice("--load-mode", loadMode, "auto", "none", "mmap", "mlock", "mmap+mlock", "dio");
        AddChoice("--lazy-mode", execution.LazyMode, "auto", "on", "off");
        if (execution.NoHost ?? constrained) args.Add("--no-host");
        else if (execution.NoHost == false) environment["LLAMA_ARG_NO_HOST"] = "0";
        if (execution.NoPinnedHostMemory ?? constrained) environment["GGML_CUDA_NO_PINNED"] = "1";
        else if (execution.NoPinnedHostMemory == false) environment["GGML_CUDA_NO_PINNED"] = "0";
        AddChoice("--fit", execution.Fit ?? (checkpoint?.Resume == true ? "off" : null), "on", "off");
        AddNumber("--fit-target", execution.FitTargetMib, 0);
        AddNumber("--moe-cache-mib", execution.MoeCacheMib, 0);

        if ((execution.PacedReadLibrary == null) != (execution.PacedReadMib == null) || execution.PacedReadMib is <= 0)
            throw new InvalidOperationException("Imatrix pacing requires paced_read_library and a positive paced_read_mib.");
        string? pacingPath = execution.PacedReadLibrary == null ? null : Path.GetFullPath(execution.PacedReadLibrary);
        if (pacingPath != null && (!OperatingSystem.IsLinux() || loadMode != "dio" || !File.Exists(pacingPath)))
            throw new InvalidOperationException("Imatrix pacing requires Linux, --load-mode dio, and an existing interposer library.");
        if (pacingPath != null && pacingPath.Any(c => char.IsWhiteSpace(c) || c == ':'))
            throw new InvalidOperationException("The imatrix pacing library path cannot contain separators recognized by LD_PRELOAD.");

        int hours = execution.MaxRuntimeHours ?? 168;
        if (hours <= 0) throw new InvalidOperationException("imatrix.execution.max_runtime_hours must be positive.");
        return new(args.ToArray(), environment, pacingPath, execution.PacedReadMib, TimeSpan.FromHours(hours), true);
    }

    internal static (string? Path, int Chunks) FindLatestCheckpoint(string outputPath)
    {
        string pattern = Path.GetFileName(outputPath) + ".at_";
        return Directory.EnumerateFiles(Path.GetDirectoryName(outputPath)!, pattern + "*")
            .Select(path => (Path: path, Chunks: int.TryParse(Path.GetFileName(path).AsSpan(pattern.Length),
                NumberStyles.None, CultureInfo.InvariantCulture, out int chunks) ? chunks : 0))
            .Where(entry => entry.Chunks > 0)
            .OrderByDescending(entry => entry.Chunks)
            .FirstOrDefault();
    }

    internal static void ValidateCheckpointCoverage(GgufTensorReadResult metadata, string identityHash, int? expectedChunks = null)
    {
        if (metadata.ImatrixCheckpointIdentity != identityHash || metadata.ImatrixChunkCount is not > 0 ||
            (expectedChunks != null && metadata.ImatrixChunkCount != expectedChunks) || metadata.ImatrixChunkSize is not > 0)
            throw new InvalidDataException("Imatrix checkpoint identity or complete chunk coverage is invalid.");
    }

    private static async Task<ImatrixCheckpointSnapshot?> ReadLatestSnapshotAsync(string outputPath, string identityHash, CancellationToken ct)
    {
        var latest = FindLatestCheckpoint(outputPath);
        if (latest.Path == null) return null;

        var reader = new GgufMetadataReader(new PythonManager(Cache.MagicQuantDirectory!));
        var metadata = await reader.ReadAsync(latest.Path, Path.GetDirectoryName(outputPath)!, ct);
        ValidateCheckpointCoverage(metadata, identityHash, latest.Chunks);
        return new(latest.Path, latest.Chunks, metadata.ImatrixChunkSize!.Value, await ComputeSha256Async(latest.Path, ct));
    }

    private static async Task WriteAtomicTextAsync(string destination, string contents, CancellationToken ct)
    {
        string staging = destination + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            await using (var stream = new FileStream(staging, FileMode.CreateNew, FileAccess.Write, FileShare.None, 4096, FileOptions.WriteThrough))
            {
                await stream.WriteAsync(Encoding.UTF8.GetBytes(contents), ct);
                stream.Flush(flushToDisk: true);
            }
            File.Move(staging, destination);
        }
        finally
        {
            File.Delete(staging);
        }
    }

    private static void CleanupPublishedCheckpoint(string imatrixDirectory)
    {
        string checkpointDirectory = Path.Combine(imatrixDirectory, "calibration-checkpoint");
        try
        {
            foreach (string snapshot in Directory.EnumerateFiles(checkpointDirectory, "worker.gguf.at_*"))
                File.Delete(snapshot);
            foreach (string partial in Directory.EnumerateFiles(checkpointDirectory, "worker.gguf.partial.*"))
                File.Delete(partial);
            File.Delete(Path.Combine(checkpointDirectory, "identity.json"));
        }
        catch (IOException ex)
        {
            AnsiConsole.MarkupLine($"[yellow]Imatrix: could not remove completed checkpoint files:[/] {Markup.Escape(ex.Message)}");
        }
        catch (UnauthorizedAccessException ex)
        {
            AnsiConsole.MarkupLine($"[yellow]Imatrix: could not remove completed checkpoint files:[/] {Markup.Escape(ex.Message)}");
        }
    }

    private static async Task<ImatrixBuildProvenance?> BuildImatrixFromDatasetTextAsync(string datasetPath, string datPath,
        string buildLogPath, ImatrixExecutionOptions options, RuntimeImatrixCheckpointConfig? checkpoint, CancellationToken ct)
    {
        AnsiConsole.MarkupLine(
            $"[grey]Imatrix: invoking llama-imatrix build from dataset:[/] [cyan]{Markup.Escape(datasetPath)}[/]");
        AnsiConsole.MarkupLine($"[grey]Imatrix: streaming llama-imatrix output to:[/] [cyan]{Markup.Escape(buildLogPath)}[/]");
        if (File.Exists(datasetPath))
        {
            long corpusSizeBytes = new FileInfo(datasetPath).Length;
            AnsiConsole.MarkupLine(
                $"[grey]Imatrix: exported corpus ready.[/] [cyan]size={Markup.Escape(FormatBytes(corpusSizeBytes))}[/]");
        }

        string llamaBin = Cache.LlamaBin ?? throw new InvalidOperationException("Cache.LlamaBin not set.");
        string binaryName = OperatingSystem.IsWindows() ? "llama-imatrix.exe" : "llama-imatrix";
        string imatrixBin = Path.Combine(llamaBin, binaryName);

        if (!File.Exists(imatrixBin))
            throw new InvalidOperationException($"Missing {binaryName}. Cannot build imatrix from dataset sources.");

        string modelName = new DirectoryInfo(Cache.ModelDirectory!).Name;
        string torchType = (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString();
        string baseModelPath = Config.Current.Source.GgufPath ??
            Path.Combine(Cache.ModelMagicQuantDirectory!, "GGUF", $"{modelName}-{torchType}.gguf");

        if (!File.Exists(baseModelPath))
            throw new InvalidOperationException($"Base model GGUF is required before dataset-based imatrix build. Missing: {baseModelPath}");

        var psi = new ProcessStartInfo
        {
            FileName = imatrixBin,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false
        };
        psi.Environment["GGML_CUDA_DISABLE_GRAPHS"] = "1";
        psi.Environment.Remove(CheckpointIntervalVariable);
        psi.Environment.Remove(CheckpointIdentityVariable);
        psi.Environment.Remove(CheckpointKeepVariable);
        foreach (var (name, value) in options.Environment) psi.Environment[name] = value;
        string? pacingHash = null;
        if (options.PacedReadLibrary != null)
        {
            psi.Environment.TryGetValue("LD_PRELOAD", out string? previousPreload);
            psi.Environment["LD_PRELOAD"] = string.IsNullOrWhiteSpace(previousPreload)
                ? options.PacedReadLibrary : options.PacedReadLibrary + ":" + previousPreload;
            psi.Environment["MQ_PACED_READ_FILE"] = Path.GetFullPath(baseModelPath);
            psi.Environment["MQ_PACED_READ_MIB"] = options.PacedReadMib!.Value.ToString(CultureInfo.InvariantCulture);
            pacingHash = await ComputeSha256Async(options.PacedReadLibrary, ct);
        }

        string[] commonArguments = ["-m", baseModelPath, "-f", datasetPath, "-fa", "off", .. options.Arguments];
        string? receiptJson = null;
        JsonElement? runtimeReceipt = null;
        string? modelHash = null;
        string? corpusHash = null;
        string? binaryHash = null;
        string? hardwareHash = null;
        Dictionary<string, string> dependencyHashes = new(StringComparer.Ordinal);
        var environmentHashes = new Dictionary<string, string>(StringComparer.Ordinal);
        if (options.RecordProvenance)
        {
            string? receiptPath = Cache.LlamaRoot is string llamaRoot ? Path.Combine(llamaRoot, LlamaRuntimeManifest.ReceiptName) : null;
            if (receiptPath != null && File.Exists(receiptPath))
            {
                receiptJson = await File.ReadAllTextAsync(receiptPath, ct);
                runtimeReceipt = JsonSerializer.Deserialize<JsonElement>(receiptJson);
            }
            binaryHash = await ComputeSha256Async(imatrixBin, ct);
            if (checkpoint != null)
            {
                var managed = LlamaRuntimeManifest.Read();
                var receipt = receiptJson == null ? null :
                    JsonSerializer.Deserialize<LlamaRuntimeReceipt>(receiptJson, LlamaRuntimeManifest.JsonOptions);
                if (receipt == null || receipt.Mode != LlamaRuntimeManifest.Managed || receipt.Revision != managed.Revision ||
                    receipt.PatchSha256 != managed.PatchSha256 || receipt.BinarySha256 == null ||
                    !receipt.BinarySha256.TryGetValue(binaryName, out var binary) || binary != binaryHash)
                    throw new InvalidOperationException("Imatrix checkpointing requires a matching managed llama.cpp runtime receipt.");
            }
            dependencyHashes = await ReadRuntimeDependencyHashesAsync(llamaBin, ct);
            modelHash = await ComputeModelSha256Async(baseModelPath, ct);
            corpusHash = await ComputeSha256Async(datasetPath, ct);
            hardwareHash = HashText(JsonSerializer.Serialize(new
            {
                RuntimeInformation.OSDescription,
                Architecture = RuntimeInformation.ProcessArchitecture.ToString(),
                Hardware = Cache.SysInfo
            }));
            foreach (var (name, value) in psi.Environment.OrderBy(entry => entry.Key, StringComparer.Ordinal))
            {
                if (value != null && (name.StartsWith("LLAMA_ARG_", StringComparison.Ordinal) ||
                    name.StartsWith("GGML_", StringComparison.Ordinal) || name.StartsWith("MQ_PACED_", StringComparison.Ordinal) ||
                    name.StartsWith("HSA_", StringComparison.Ordinal) || name.StartsWith("OMP_", StringComparison.Ordinal) ||
                    name is "LD_PRELOAD" or "LD_LIBRARY_PATH" or "HIP_VISIBLE_DEVICES" or "ROCR_VISIBLE_DEVICES" or
                        "CUDA_VISIBLE_DEVICES" or "GPU_DEVICE_ORDINAL" or "ZE_AFFINITY_MASK" or "ONEAPI_DEVICE_SELECTOR"))
                    environmentHashes[name] = HashText(value);
            }
        }

        string workerOutput = datPath;
        ImatrixCheckpointSnapshot? resumed = null;
        string? checkpointDirectory = null;
        string? checkpointIdentityHash = null;
        if (checkpoint != null)
        {
            checkpointDirectory = Path.Combine(Path.GetDirectoryName(datPath)!, "calibration-checkpoint");
            Directory.CreateDirectory(checkpointDirectory);
        }
        if (checkpointDirectory != null)
        {
            var identity = new ImatrixCheckpointIdentity(modelHash!, corpusHash!, binaryHash!, HashText(receiptJson!), dependencyHashes, commonArguments,
                environmentHashes, hardwareHash!, pacingHash, checkpoint!.IntervalChunks);
            string expected = JsonSerializer.Serialize(identity);
            checkpointIdentityHash = HashText(expected);
            string identityPath = Path.Combine(checkpointDirectory, "identity.json");
            workerOutput = Path.GetFullPath(Path.Combine(checkpointDirectory, "worker.gguf"));
            bool hasSnapshot = FindLatestCheckpoint(workerOutput).Path != null;
            string? previousIdentity = File.Exists(identityPath) ? await File.ReadAllTextAsync(identityPath, ct) : null;
            if (hasSnapshot && previousIdentity != expected)
                throw new InvalidDataException("Imatrix checkpoint is incompatible with this model, corpus, runtime or execution profile. Keep it separately before starting a new calibration.");
            if (hasSnapshot && !checkpoint.Resume)
                throw new InvalidOperationException("An imatrix checkpoint exists and resume is disabled. Move the checkpoint directory before starting a new calibration.");
            resumed = await ReadLatestSnapshotAsync(workerOutput, checkpointIdentityHash, ct);
            if (resumed == null && previousIdentity != null && previousIdentity != expected)
                File.Delete(identityPath);
            if (!File.Exists(identityPath)) await WriteAtomicTextAsync(identityPath, expected, ct);

            File.Delete(workerOutput);
            psi.Environment[CheckpointIntervalVariable] = checkpoint.IntervalChunks.ToString(CultureInfo.InvariantCulture);
            psi.Environment[CheckpointIdentityVariable] = checkpointIdentityHash;
            psi.Environment[CheckpointKeepVariable] = RetainedCheckpoints.ToString(CultureInfo.InvariantCulture);
        }
        foreach (var arg in commonArguments) psi.ArgumentList.Add(arg);
        psi.ArgumentList.Add("-o");
        psi.ArgumentList.Add(workerOutput);
        if (resumed != null)
        {
            psi.ArgumentList.Add("--in-file");
            psi.ArgumentList.Add(resumed.Path);
            psi.ArgumentList.Add("--chunk");
            psi.ArgumentList.Add(resumed.CompletedChunks.ToString(CultureInfo.InvariantCulture));
        }

        string launchedCommand = string.Join(' ', new[] { imatrixBin }.Concat(psi.ArgumentList).Select(arg => JsonSerializer.Serialize(arg)));

        AnsiConsole.MarkupLine($"[grey]Imatrix: launching command:[/] [cyan]{Markup.Escape(launchedCommand)}[/]");

        await using var buildLog = new StreamWriter(buildLogPath, append: true, Encoding.UTF8);
        await buildLog.WriteLineAsync($"[{DateTime.UtcNow:O}] Launch: {launchedCommand}");
        await buildLog.FlushAsync();

        using var p = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start llama-imatrix process.");

        using var writeLock = new SemaphoreSlim(1, 1);
        var startedUtc = DateTime.UtcNow;
        var maxRuntime = options.MaximumRuntime;
        int outputLineCount = 0;
        bool datDetected = false;
        long lastDatSize = -1;

        Task stdoutTask = PumpProcessStreamAsync(p.StandardOutput, "stdout", buildLog, writeLock, line =>
        {
            Interlocked.Increment(ref outputLineCount);
            if (Cache.VerboseProcessOutput)
                AnsiConsole.MarkupLine($"[grey]llama-imatrix stdout:[/] {Markup.Escape(line)}");
        }, ct);

        Task stderrTask = PumpProcessStreamAsync(p.StandardError, "stderr", buildLog, writeLock, line =>
        {
            Interlocked.Increment(ref outputLineCount);
            if (Cache.VerboseProcessOutput)
                AnsiConsole.MarkupLine($"[grey]llama-imatrix stderr:[/] {Markup.Escape(line)}");
        }, ct);

        try
        {
            Task exitWait = p.WaitForExitAsync(ct);
            while (await Task.WhenAny(exitWait, Task.Delay(TimeSpan.FromSeconds(30), ct)) != exitWait)
            {
                ct.ThrowIfCancellationRequested();
                var elapsed = DateTime.UtcNow - startedUtc;
                bool datExists = File.Exists(workerOutput);
                string datSizeText = "n/a";
                if (datExists)
                {
                    long datSize = new FileInfo(workerOutput).Length;
                    datSizeText = FormatBytes(datSize);
                    if (!datDetected)
                    {
                        datDetected = true;
                        AnsiConsole.MarkupLine($"[green]Imatrix: output file detected:[/] [cyan]{Markup.Escape(workerOutput)}[/]");
                    }
                    if (datSize != lastDatSize)
                    {
                        lastDatSize = datSize;
                        AnsiConsole.MarkupLine($"[green]Imatrix: output file size now[/] [cyan]{Markup.Escape(datSizeText)}[/]");
                    }
                }
                string corpusSizeText = File.Exists(datasetPath) ? FormatBytes(new FileInfo(datasetPath).Length) : "n/a";
                if (elapsed > maxRuntime)
                {
                    await buildLog.WriteLineAsync($"[{DateTime.UtcNow:O}] Timeout after {elapsed}. Killing llama-imatrix.");
                    throw new TimeoutException(
                        $"llama-imatrix exceeded safeguard runtime of {maxRuntime}. Process was terminated. See imatrix.build.log.");
                }
                AnsiConsole.MarkupLine(
                    $"[grey]Imatrix: llama-imatrix still running... elapsed[/] [cyan]{elapsed:hh\\:mm\\:ss}[/]" +
                    $"[grey], output lines[/] [cyan]{Volatile.Read(ref outputLineCount)}[/]" +
                    $"[grey], dat_exists[/] [cyan]{datExists}[/]" +
                    $"[grey], dat_size[/] [cyan]{Markup.Escape(datSizeText)}[/]" +
                    $"[grey], corpus_size[/] [cyan]{Markup.Escape(corpusSizeText)}[/]" +
                    $"[grey], log[/] [cyan]{Markup.Escape(buildLogPath)}[/]");
            }
            await exitWait;
        }
        finally
        {
            try
            {
                if (!p.HasExited) p.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException) when (p.HasExited) { }
            await p.WaitForExitAsync();
            try { await Task.WhenAll(stdoutTask, stderrTask); }
            catch (OperationCanceledException) when (ct.IsCancellationRequested) { }
            await buildLog.FlushAsync();
        }

        if (p.ExitCode != 0)
            throw new InvalidOperationException("llama-imatrix failed. See imatrix.build.log.");

        ImatrixCheckpointSnapshot? lastSaved = null;
        int extraTensorArg = Array.IndexOf(options.Arguments, "--collect-tensors");
        GgufTensorReadResult? completedMetadata = null;
        if (checkpointDirectory != null || extraTensorArg >= 0)
        {
            var reader = new GgufMetadataReader(new PythonManager(Cache.MagicQuantDirectory!));
            completedMetadata = await reader.ReadAsync(workerOutput, checkpointDirectory ?? Path.GetDirectoryName(workerOutput)!, ct);
            if (extraTensorArg >= 0)
                ValidateExtraTensorCoverage(completedMetadata, options.Arguments[extraTensorArg + 1].Split(','));
        }
        if (checkpointDirectory != null)
        {
            var metadata = completedMetadata!;
            ValidateCheckpointCoverage(metadata, checkpointIdentityHash!);
            if (resumed != null && (metadata.ImatrixChunkCount < resumed.CompletedChunks || metadata.ImatrixChunkSize != resumed.ChunkSize))
                throw new InvalidDataException("The completed imatrix lacks valid cumulative chunk coverage.");
            lastSaved = await ReadLatestSnapshotAsync(workerOutput, checkpointIdentityHash!, ct);
            if (lastSaved != null && (metadata.ImatrixChunkCount < lastSaved.CompletedChunks || metadata.ImatrixChunkSize != lastSaved.ChunkSize))
                throw new InvalidDataException("The completed imatrix has less coverage than its latest checkpoint.");
            ct.ThrowIfCancellationRequested();
            File.Move(workerOutput, datPath, overwrite: true);
        }

        AnsiConsole.MarkupLine($"[green]Imatrix: llama-imatrix completed successfully.[/] [grey]exit={p.ExitCode}[/]");
        return options.RecordProvenance
            ? new(modelHash!, corpusHash!, binaryHash!, runtimeReceipt, dependencyHashes, psi.ArgumentList.ToArray(), environmentHashes,
                hardwareHash!, pacingHash, checkpoint?.IntervalChunks, checkpointIdentityHash,
                resumed?.CompletedChunks, resumed?.Sha256, lastSaved?.CompletedChunks, lastSaved?.Sha256)
            : null;
    }

    internal static void ValidateExtraTensorCoverage(GgufTensorReadResult metadata, IEnumerable<string> required)
    {
        var available = metadata.TensorNames.ToHashSet(StringComparer.Ordinal);
        var missing = required.Where(name => !available.Contains(name + ".in_sum2") ||
            !available.Contains(name + ".counts")).ToArray();
        if (missing.Length != 0)
            throw new InvalidDataException($"Calibration did not collect the requested tensor statistics: {string.Join(", ", missing)}");
    }

    private static async Task<LocalDatasetExportSummary> ExportLocalDatasetToCorpusAsync(
        string datasetPath,
        string exportedCorpusPath,
        string? splitPropertyPath,
        string buildLogPath,
        CancellationToken ct)
    {
        string ext = Path.GetExtension(datasetPath).ToLowerInvariant();
        if (ext is not ".json" and not ".jsonl")
            throw new InvalidOperationException($"Unsupported local dataset extension '{ext}'.");

        int totalRows = 0;
        int structuredRows = 0;
        int extractedTextBlocks = 0;
        int rowsWithMissingSplitProperty = 0;
        bool usingSplitProperty = !string.IsNullOrWhiteSpace(splitPropertyPath);

        await using var writer = new StreamWriter(exportedCorpusPath, false, Encoding.UTF8);

        if (ext == ".jsonl")
        {
            using var reader = new StreamReader(datasetPath, Encoding.UTF8);
            while (await reader.ReadLineAsync(ct) is { } line)
            {
                ct.ThrowIfCancellationRequested();
                if (string.IsNullOrWhiteSpace(line))
                    continue;

                totalRows++;
                string trimmed = line.TrimStart();
                bool looksStructured = trimmed.StartsWith("{", StringComparison.Ordinal) || trimmed.StartsWith("[", StringComparison.Ordinal);
                if (looksStructured)
                    structuredRows++;

                bool rowMissingRequestedSplit;
                foreach (string text in ExtractCorpusTextFromJsonPayload(line, splitPropertyPath, out rowMissingRequestedSplit))
                {
                    await writer.WriteLineAsync(text);
                    await writer.WriteLineAsync();
                    extractedTextBlocks++;
                }

                if (rowMissingRequestedSplit)
                    rowsWithMissingSplitProperty++;
            }
        }
        else
        {
            string json = await File.ReadAllTextAsync(datasetPath, ct);
            using var doc = JsonDocument.Parse(json);

            if (doc.RootElement.ValueKind is JsonValueKind.Object or JsonValueKind.Array)
                structuredRows = 1;

            if (doc.RootElement.ValueKind == JsonValueKind.Array)
            {
                foreach (var row in doc.RootElement.EnumerateArray())
                {
                    totalRows++;
                    bool rowMissingRequestedSplit;
                    foreach (string text in ExtractCorpusTextFromElement(row, splitPropertyPath, out rowMissingRequestedSplit))
                    {
                        await writer.WriteLineAsync(text);
                        await writer.WriteLineAsync();
                        extractedTextBlocks++;
                    }

                    if (rowMissingRequestedSplit)
                        rowsWithMissingSplitProperty++;
                }
            }
            else
            {
                totalRows = 1;
                bool rowMissingRequestedSplit;
                foreach (string text in ExtractCorpusTextFromElement(doc.RootElement, splitPropertyPath, out rowMissingRequestedSplit))
                {
                    await writer.WriteLineAsync(text);
                    await writer.WriteLineAsync();
                    extractedTextBlocks++;
                }

                if (rowMissingRequestedSplit)
                    rowsWithMissingSplitProperty++;
            }
        }

        await writer.FlushAsync();

        if (usingSplitProperty && extractedTextBlocks == 0)
        {
            throw new InvalidOperationException(
                $"Local dataset split/property '{splitPropertyPath}' was requested but no text could be extracted from '{datasetPath}'. " +
                "Verify the property/path exists in your JSON rows.");
        }

        if (extractedTextBlocks == 0)
            throw new InvalidOperationException(
                $"No usable text content was extracted from local dataset file '{datasetPath}'.");

        await File.AppendAllTextAsync(
            buildLogPath,
            $"[{DateTime.UtcNow:O}] Local dataset export: src={datasetPath}, out={exportedCorpusPath}, " +
            $"split_property={(splitPropertyPath ?? "<fallback-recursive>")}, rows={totalRows}, structured_rows={structuredRows}, " +
            $"rows_missing_split={rowsWithMissingSplitProperty}, extracted_text_blocks={extractedTextBlocks}{Environment.NewLine}",
            ct);

        return new LocalDatasetExportSummary(totalRows, structuredRows, extractedTextBlocks, rowsWithMissingSplitProperty);
    }

    private static IEnumerable<string> ExtractCorpusTextFromJsonPayload(string payload, string? splitPropertyPath, out bool missingRequestedSplit)
    {
        missingRequestedSplit = false;
        try
        {
            using var doc = JsonDocument.Parse(payload);
            return ExtractCorpusTextFromElement(doc.RootElement, splitPropertyPath, out missingRequestedSplit).ToList();
        }
        catch (JsonException)
        {
            if (splitPropertyPath == null && LooksLikeUsefulText(payload))
                return new[] { payload.Trim() };

            if (splitPropertyPath != null)
                missingRequestedSplit = true;

            return Array.Empty<string>();
        }
    }

    private static IEnumerable<string> ExtractCorpusTextFromElement(JsonElement element, string? splitPropertyPath, out bool missingRequestedSplit)
    {
        missingRequestedSplit = false;

        if (!string.IsNullOrWhiteSpace(splitPropertyPath))
        {
            if (!TryResolveJsonPath(element, splitPropertyPath!, out JsonElement resolved))
            {
                missingRequestedSplit = true;
                return Array.Empty<string>();
            }

            var pathTexts = new List<string>();
            CollectText(resolved, pathTexts);
            return NormalizeDistinct(pathTexts);
        }

        var texts = new List<string>();
        CollectText(element, texts);
        return NormalizeDistinct(texts);
    }

    private static IEnumerable<string> NormalizeDistinct(List<string> texts)
    {
        // de-dup while preserving order
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var text in texts)
        {
            string normalized = Regex.Replace(text.Trim(), "\\s+", " ");
            if (normalized.Length == 0)
                continue;

            if (seen.Add(normalized))
                yield return normalized;
        }
    }

    private static bool TryResolveJsonPath(JsonElement row, string splitPropertyPath, out JsonElement resolved)
    {
        resolved = row;
        foreach (string rawSegment in splitPropertyPath.Split('.', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (resolved.ValueKind == JsonValueKind.Object)
            {
                if (!TryGetPropertyCaseInsensitive(resolved, rawSegment, out resolved))
                    return false;
                continue;
            }

            if (resolved.ValueKind == JsonValueKind.Array)
            {
                if (int.TryParse(rawSegment, out int index))
                {
                    if (index < 0 || index >= resolved.GetArrayLength())
                        return false;

                    resolved = resolved[index];
                    continue;
                }

                // if segment points to a property on each array element, gather all hits
                var hits = new List<JsonElement>();
                foreach (var item in resolved.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.Object && TryGetPropertyCaseInsensitive(item, rawSegment, out JsonElement value))
                        hits.Add(value);
                }

                if (hits.Count == 0)
                    return false;

                using var hitsDoc = JsonDocument.Parse(JsonSerializer.Serialize(hits));
                resolved = hitsDoc.RootElement.Clone();
                continue;
            }

            return false;
        }

        return true;
    }

    private static bool TryGetPropertyCaseInsensitive(JsonElement obj, string name, out JsonElement value)
    {
        foreach (var prop in obj.EnumerateObject())
        {
            if (string.Equals(prop.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                value = prop.Value;
                return true;
            }
        }

        value = default;
        return false;
    }

    private static void CollectText(JsonElement element, List<string> sink)
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.String:
                string value = element.GetString() ?? string.Empty;
                if (LooksLikeUsefulText(value))
                    sink.Add(value);
                break;
            case JsonValueKind.Array:
                foreach (var item in element.EnumerateArray())
                    CollectText(item, sink);
                break;
            case JsonValueKind.Object:
                foreach (var prop in element.EnumerateObject())
                {
                    if (prop.Value.ValueKind == JsonValueKind.String)
                    {
                        string text = prop.Value.GetString() ?? string.Empty;
                        if (IsLikelyTextFieldName(prop.Name) || LooksLikeUsefulText(text))
                            sink.Add(text);
                    }
                    else
                    {
                        CollectText(prop.Value, sink);
                    }
                }
                break;
        }
    }

    private static bool LooksLikeUsefulText(string value)
    {
        string trimmed = value.Trim();
        if (trimmed.Length < 4)
            return false;

        bool hasLetter = trimmed.Any(char.IsLetter);
        bool hasWordBreak = trimmed.Contains(' ') || trimmed.Contains('\t') || trimmed.Contains('\n');
        return hasLetter && (hasWordBreak || trimmed.Length >= 20);
    }

    private static bool IsLikelyTextFieldName(string fieldName) =>
        fieldName.Equals("text", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("content", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("prompt", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("completion", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("response", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("instruction", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("input", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("output", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("question", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("answer", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("value", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("body", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("message", StringComparison.OrdinalIgnoreCase) ||
        fieldName.Equals("messages", StringComparison.OrdinalIgnoreCase);

    private static async Task PumpProcessStreamAsync(
        StreamReader reader,
        string label,
        StreamWriter buildLog,
        SemaphoreSlim writeLock,
        Action<string> onLine,
        CancellationToken ct)
    {
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            string? line = await reader.ReadLineAsync(ct);
            if (line == null)
                break;

            onLine(line);
            await writeLock.WaitAsync(ct);
            try
            {
                await buildLog.WriteLineAsync($"[llama-imatrix {label}] {line}");
                await buildLog.FlushAsync();
            }
            finally
            {
                writeLock.Release();
            }
        }
    }

    private static string FormatBytes(long sizeBytes)
    {
        string[] units = ["B", "KB", "MB", "GB", "TB"];
        double size = sizeBytes;
        int unit = 0;
        while (size >= 1024 && unit < units.Length - 1)
        {
            size /= 1024;
            unit++;
        }

        return $"{size:0.0} {units[unit]}";
    }

    private sealed record LocalDatasetExportSummary(int TotalRows, int StructuredRows, int ExtractedTextBlocks, int RowsMissingSplitProperty);

    private static string ResolvePythonExecutableOrThrow()
    {
        if (string.IsNullOrWhiteSpace(Cache.MagicQuantDirectory))
            throw new InvalidOperationException("Cache.MagicQuantDirectory is not set.");

        var py = new PythonManager(Cache.MagicQuantDirectory);
        string pythonExe = py.GetPythonExecutable();

        if (!File.Exists(pythonExe))
            throw new InvalidOperationException(
                $"Python environment is missing or broken at '{pythonExe}'. Re-run initialize-llama-cpp.");

        return pythonExe;
    }
}
