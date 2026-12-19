using System.Text.Json;
using System.Text.Json.Nodes;
using System.Diagnostics;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Services;
using Microsoft.EntityFrameworkCore;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using Spectre.Console;

namespace MagicQuant.Commands;

public sealed class CloneRepositoryQuants : ICommand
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

    private static readonly string[] CloneBenchmarkDomains = ["general"];
    private const string CloneTensorPolicyPropertyName = "cloneTensorPolicy";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    public async Task Run(List<CliArg> args)
    {
        if (args.Any(a => string.Equals(a.Name, "help", StringComparison.OrdinalIgnoreCase)))
        {
            ShowHelp();
            return;
        }

        bool allowMissingManifestTensors = args.Any(a => string.Equals(a.Name, CloneManifestTensorMapBuildService.AllowMissingManifestTensorsFlag, StringComparison.OrdinalIgnoreCase));
        string? missingManifestBaseQuantName = Get(args, CloneManifestTensorMapBuildService.MissingManifestBaseQuantFlag);
        bool hasMissingManifestBaseQuantOverride = !string.IsNullOrWhiteSpace(missingManifestBaseQuantName);
        string? benchmarkCorpus = Get(args, "benchmark-corpus");
        if (benchmarkCorpus != null)
        {
            benchmarkCorpus = Path.GetFullPath(benchmarkCorpus);
            if (!File.Exists(benchmarkCorpus) || new FileInfo(benchmarkCorpus).Length == 0)
                throw new ArgumentException("--benchmark-corpus must name an existing nonempty frozen text file.");
        }
        IReadOnlyDictionary<string, string>? corpusOverrides = benchmarkCorpus == null
            ? null : new Dictionary<string, string> { ["general"] = benchmarkCorpus };

        string? modelDirRaw = Get(args, "model-dir");
        if (string.IsNullOrWhiteSpace(modelDirRaw))
            modelDirRaw = Config.Current.Paths.ModelDir;

        if (string.IsNullOrWhiteSpace(modelDirRaw))
            throw new InvalidOperationException("Clone mode requires --model-dir or paths.model_dir in YAML.");

        string fullModelPath = Path.GetFullPath(modelDirRaw);
        if (!Directory.Exists(fullModelPath))
            throw new DirectoryNotFoundException($"Model directory does not exist: {fullModelPath}");

        var safeTensorFiles = Directory.GetFiles(fullModelPath, "*.safetensors", SearchOption.TopDirectoryOnly);
        if (safeTensorFiles.Length == 0)
            throw new InvalidOperationException($"No .safetensors files were found in model directory: {fullModelPath}");

        Cache.ModelDirectory = fullModelPath;
        Cache.ModelMagicQuantDirectory = Path.Combine(fullModelPath, "MagicQuant");
        ModelRuntimePathService.InitializeForCurrentModel();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await new ExternalBaselineCacheCleanupService().CleanupStaleArtifactsAsync();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await new ScratchStorageService(new ModelArtifactPathService()).CleanupStaleScratchArtifactsAsync();
        Cache.ForceRefreshHardwareProbe = Config.Current.Flags.ForceRefreshHardwareProbe;
        Cache.UseImatrix = Config.Current.Flags.UseImatrix;
        Cache.ForceImatrixRebuild = Config.Current.Flags.ForceImatrixRebuild;
        Cache.SuppressBenchmarkPersistence = true;

        RuntimeSearchSpace.ResetForNewModel();
        RuntimeSearchSpace.SetImatrixAvailability(false);
        RuntimeSearchSpace.AllowHighPrecisionHybrids = Config.Current.Flags.AllowHighPrecisionHybrids;

        JsonHelper.DetectAndSetTorchType(Cache.ModelDirectory);
        Directory.CreateDirectory(Cache.ModelMagicQuantDirectory);

        Cache.OutputDirectory = ResolveAndValidateOutputDirectory(args);
        if (benchmarkCorpus != null && PathSafety.Contains(Cache.OutputDirectory!, benchmarkCorpus))
            throw new ArgumentException("--benchmark-corpus must be outside the export directory, which clone mode cleans.");

        AnsiConsole.Write(new Rule("[yellow]Repository Quant Clone Mode[/]") { Justification = Justify.Left });
        AnsiConsole.MarkupLine($"Model Path:   [blue]{Markup.Escape(Cache.ModelDirectory)}[/]");
        AnsiConsole.MarkupLine($"Work Path:    [blue]{Markup.Escape(Cache.ModelMagicQuantDirectory)}[/]");
        AnsiConsole.MarkupLine($"Export Path:  [blue]{Markup.Escape(Cache.OutputDirectory ?? "n/a")}[/]");
        AnsiConsole.MarkupLine($"Reuse final artifacts: {(Config.ReuseExistingFinalArtifacts ? "[green]yes[/]" : "[grey]no[/]")}");
        AnsiConsole.MarkupLine($"Allow missing manifest tensors: {(allowMissingManifestTensors || hasMissingManifestBaseQuantOverride ? "[yellow]yes[/]" : "[grey]no[/]")}");
        AnsiConsole.MarkupLine(hasMissingManifestBaseQuantOverride
            ? $"Missing-manifest base quant override: [yellow]{Markup.Escape(missingManifestBaseQuantName!)}[/]"
            : "Missing-manifest base quant override: [grey]none[/]");

        AnsiConsole.MarkupLine("Getting safetensors hash. This may take a bit, please wait...");
        Cache.CurrentModelId = await MagicQuantModelId.GetRunModelIdAsync(Cache.ModelDirectory);
        AnsiConsole.MarkupLine($"[green]Model ID Created/Found:[/] [cyan]{Markup.Escape(Cache.CurrentModelId)}[/]");

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await EnsureSqliteReadyAsync();

        var pyManager = new PythonManager(Cache.MagicQuantDirectory!);
        var hf = new HuggingFaceBaselineService(pyManager);
        var manifestService = new RepositoryCloneManifestService(hf);

        string? sourceRepo = Get(args, "source-repo") ?? Get(args, "clone-repo");
        string? sourceJson = Get(args, "source-json") ?? Get(args, "clone-json");

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var (manifest, manifestLocalPath, sourceDescription) = await manifestService.ResolveAsync(
            sourceRepo,
            sourceJson,
            Cache.ModelMagicQuantDirectory!,
            CancellationToken.None);

        Console.WriteLine("Clone input metadata resolved. A missing native conversion or calibration may require additional workspace. Existing clone output is cleaned after approval.");
        WritePreview.Require(Cache.OutputDirectory!, manifest.Artifacts.Select(a => new WriteItem(
            a.FileName, a.FileName, manifest.SourceModelId ?? sourceDescription,
            File.Exists(Path.Combine(Cache.OutputDirectory!,a.FileName)) ? "replace" : "build", (long?)a.SourceSizeBytes)));
        var sourceClonePolicies = LoadCloneArtifactPolicies(manifestLocalPath);
        string? componentInput = Get(args, "qualified-component-gguf");
        var qualifiedArtifacts = manifest.Artifacts
            .Select(artifact => (artifact.FileName, Qualification: QualifiedCloneRequest.Read(artifact)))
            .Where(item => item.Qualification != null)
            .ToDictionary(item => item.FileName, item => item.Qualification!, StringComparer.OrdinalIgnoreCase);
        if (qualifiedArtifacts.Count > 0)
        {
            if (string.IsNullOrWhiteSpace(componentInput))
                throw new InvalidOperationException("Component-aware clones require --qualified-component-gguf.");
            componentInput = Path.GetFullPath(componentInput);
            if (!File.Exists(componentInput) || PathSafety.Contains(Cache.OutputDirectory!, componentInput))
                throw new InvalidOperationException("The component GGUF must exist outside the clone export directory.");
            if (allowMissingManifestTensors || hasMissingManifestBaseQuantOverride ||
                qualifiedArtifacts.Keys.Any(name =>
                    sourceClonePolicies.TryGetValue(name, out var policy) &&
                    (policy.AllowMissingManifestTensors || !string.IsNullOrWhiteSpace(policy.MissingManifestBaseQuantName))))
                throw new InvalidOperationException("Component-aware clones require a complete exact tensor map.");
        }
        else if (componentInput != null)
            throw new InvalidOperationException("--qualified-component-gguf requires a clone manifest with component qualification.");

        var benchmarkService = new BenchmarkService(pyManager);
        var quantizationService = new QuantizationService(benchmarkService);
        var imatrixService = new ImatrixService();
        var cloneBuildService = new CloneManifestTensorMapBuildService(quantizationService, imatrixService);

        string baseModelGgufPath = await quantizationService.EnsureBaseModelFileAsync(true);
        if (OperatingSystem.IsLinux() && Config.Current.Source.PreferVerifiedTensorGraph &&
            Config.Current.Source.TensorInventoryDirectory is string inventoryDirectory)
        {
            var inventory = new TensorInventoryStore(Path.Combine(inventoryDirectory, "tensor-inventory.sqlite"));
            var ingestion = new TensorInventoryIngestion(new GgufMetadataReader(pyManager), inventory);
            var source = await ingestion.RegisterLocalAsync(baseModelGgufPath, revision: null,
                inventoryDirectory, MagicQuant.Runtime.RunCancellation.Token);
            await new DurableTensorPayloadStore(pyManager, inventory).RecoverAsync(
                Path.Combine(inventoryDirectory, "encoded-packs"), MagicQuant.Runtime.RunCancellation.Token);
            quantizationService.ConfigureTensorGraph(inventory, source, inventoryDirectory);
        }

        var preservationPolicies = manifest.Artifacts.Select(artifact => artifact.SourcePreservation)
            .OfType<SourceTensorPreservation>().ToArray();
        GgufTensorReadResult? preservationSource = null;
        string? nativeHash = null;
        if (preservationPolicies.Length > 0)
        {
            nativeHash = await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(
                baseModelGgufPath, MagicQuant.Runtime.RunCancellation.Token);
            foreach (var policy in preservationPolicies)
                RepositoryCloneManifestService.VerifySourcePreservation(policy, nativeHash, Config.FreezeTensorNames);
        }

        if (qualifiedArtifacts.Count > 0)
        {
            var ct = MagicQuant.Runtime.RunCancellation.Token;
            nativeHash ??= await BenchmarkEvidenceService.HashFileAsync(baseModelGgufPath, ct);
            var componentReader = new GgufMetadataReader(pyManager);
            var nativeMetadata = await componentReader.ReadAsync(baseModelGgufPath, Cache.ModelMagicQuantDirectory!, ct,
                freezeFormats: Config.FreezeFormats, freezeTensorNames: Config.FreezeTensorNames, fingerprintProtectedPayloads: false);
            var nativeNames = nativeMetadata.TensorNames.ToHashSet(StringComparer.Ordinal);
            foreach (var artifact in manifest.Artifacts.Where(a => qualifiedArtifacts.ContainsKey(a.FileName)))
                if (!nativeNames.SetEquals(artifact.TensorTypes.Keys))
                    throw new InvalidDataException($"Clone artifact '{artifact.FileName}' does not specify the complete authoritative tensor map.");
            foreach (var qualification in qualifiedArtifacts.Values.DistinctBy(QualifiedCloneRequest.Identity))
            {
                if (!string.Equals(nativeHash, qualification.AuthoritativeSourceSha256, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Clone source does not match the qualified component's authoritative checkpoint.");
                var tensors = qualification.SelectedPayload!.Tensors;
                foreach (var (name, tensor) in tensors)
                    if (nativeMetadata.ProtectedTensors.ContainsKey(name) ||
                        !nativeMetadata.TensorShapes.TryGetValue(name, out var shape) || shape != tensor.Shape)
                        throw new InvalidDataException($"Qualified component tensor '{name}' conflicts with authoritative tensor metadata.");
                var metadata = await componentReader.ReadAsync(componentInput!, Cache.ModelMagicQuantDirectory!, ct,
                    protectedNames: tensors.Keys.ToArray());
                _ = ModelResourceFootprint.Measure(new FileInfo(componentInput!).Length, metadata, tensors);
                if (!JsonElement.DeepEquals(metadata.ProtectedOptions, qualification.SelectedPayload.TensorOptions))
                    throw new InvalidDataException("Component carrier tensor options do not match the qualification receipt.");
            }
        }

        var sidecarService = new ModelSidecarArtifactService(pyManager);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await sidecarService.EnsureMmprojArtifactAvailableAsync();

        var architectureFamilyService = new ArchitectureFamilyService(pyManager);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await architectureFamilyService.EnsureCurrentArchitectureFamilyAsync(baseModelGgufPath);

        var tensorGroupProfileService = new TensorGroupProfileService();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await tensorGroupProfileService.EnsureCurrentProfileAsync();

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var resolvedCustomBaselines = await hf.PrecheckAndRegisterConfiguredBaselinesAsync();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        bool pinnedCalibration = Config.Current.Imatrix.RequiredExistingPath != null;
        if (!pinnedCalibration)
            await new TargetedRelearnService().PlanConfirmAndExecuteAsync(resolvedCustomBaselines);

        var imatrixRequest = new ImatrixRequest
        {
            UseImatrix = Cache.UseImatrix,
            ForceRebuild = Cache.ForceImatrixRebuild,
            ImatrixUrl = Config.Current.Imatrix.ImatrixUrl,
            DatasetRepo = Config.Current.Imatrix.DatasetRepo,
            DatasetSplit = Config.Current.Imatrix.DatasetSplit,
            DatasetConfig = Config.Current.Imatrix.DatasetConfig,
            LocalDatasetFile = Config.Current.Imatrix.DatasetLocalFile,
            ModelDirectory = Cache.ModelDirectory!,
            MagicQuantDirectory = Cache.ModelMagicQuantDirectory!
        };

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var imatrixEnsureResult = await imatrixService.EnsureImatrixAsync(imatrixRequest,
            ct: MagicQuant.Runtime.RunCancellation.Token, reuseOnly: pinnedCalibration);
        RuntimeSearchSpace.SetImatrixAvailability(imatrixEnsureResult.Available);
        if (pinnedCalibration)
        {
            await ImatrixService.ValidateRequiredExistingAsync(imatrixEnsureResult, pyManager,
                MagicQuant.Runtime.RunCancellation.Token);
            await new TargetedRelearnService().PlanConfirmAndExecuteAsync(resolvedCustomBaselines);
        }

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await CleanOutputDirectoryAsync(Cache.OutputDirectory!, Config.ReuseExistingFinalArtifacts);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var archivedManifestFiles = await CopySourceManifestFilesAsync(
            outputDirectory: Cache.OutputDirectory!,
            sourceManifestLocalPath: manifestLocalPath,
            sourceRepo: sourceRepo,
            sourceJson: sourceJson,
            huggingFace: hf,
            ct: CancellationToken.None);

        // Always place the clone source manifest in the output manifest folder, stamped with this clone source.
        manifest.SourceRepository = sourceRepo;
        manifest.SourceJson = string.IsNullOrWhiteSpace(sourceRepo) ? sourceDescription : manifest.SourceJson;
        string outputCloneManifestPath = MagicQuantManifestPathService.GetManifestFilePath(Cache.OutputDirectory!, MagicQuantManifestPathService.CloneConfigsFileName);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await File.WriteAllTextAsync(outputCloneManifestPath, JsonSerializer.Serialize(manifest, JsonOptions));
        archivedManifestFiles.Add(MagicQuantManifestPathService.CloneConfigsFileName);

        var cloneBuildResults = new Dictionary<string, CloneManifestTensorMapBuildResult>(StringComparer.OrdinalIgnoreCase);

        var records = new List<CloneArtifactBuildRecord>();
        // Always enter the evidence-aware evaluator. The release summary is an output,
        // not a cache key; exact build proof and evaluation proof are separate checks.
        {
            string q8QuantizationKey = BaselineQuants.Q8_0.Names[0];
            string nativeQuantizationKey = (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString();
            string cloneBenchmarkRootDir = Path.Combine(Cache.ModelMagicQuantDirectory!, "CloneBenchmarks");
            string nativeBenchDir = Path.Combine(cloneBenchmarkRootDir, nativeQuantizationKey);
            string nativeLogitsDir = Path.Combine(nativeBenchDir, "logits");
            string pplCorporaDir = Path.Combine(cloneBenchmarkRootDir, "_ppl_corpora");

            bool loadedPlanFromCache = !Cache.ForceRefreshHardwareProbe &&
                                       await benchmarkService.TryInitializeDynamicExecutionPlanFromCacheAsync(
                                           q8QuantizationKey: q8QuantizationKey,
                                           nativeModelPath: baseModelGgufPath,
                                           nativeQuantizationKey: nativeQuantizationKey);

            if (loadedPlanFromCache)
            {
                AnsiConsole.MarkupLine("[grey]Clone mode reused the DB-backed hardware execution plan; no Q8 probe rebuild was needed.[/]");
            }
            else
            {
                AnsiConsole.MarkupLine(Cache.ForceRefreshHardwareProbe
                    ? "[yellow]Hardware probe refresh requested; rebuilding Q8 probe and updating SQLite execution-plan cache.[/]"
                    : "[grey]No reusable hardware execution-plan cache row found; building one Q8 probe and saving it to SQLite.[/]");

                await using var q8Lease = await quantizationService.BuildPureQ8ProbeLeaseAsync();
                await benchmarkService.EnsureDynamicExecutionPlanAsync(
                    q8ModelPath: q8Lease.GgufPath,
                    nativeModelPath: baseModelGgufPath,
                    q8QuantizationKey: q8QuantizationKey,
                    nativeQuantizationKey: nativeQuantizationKey,
                    discoveryTokenTarget: 8192,
                    forceRediscovery: Cache.ForceRefreshHardwareProbe);
            }

            await EnsureCloneNativeBenchmarkArtifactsReadyAsync(
                benchmarkService: benchmarkService,
                nativeModelQuant: HybridQuant.CreatePureBaseline(BaselineQuants.GetBF16Quant()),
                nativeModelPath: baseModelGgufPath,
                nativeBenchDir: nativeBenchDir,
                nativeLogitsDir: nativeLogitsDir,
                pplCorporaDir: pplCorporaDir,
                corpusOverrides: corpusOverrides);

            foreach (var artifact in manifest.Artifacts)
            {
                string outputFile = Path.Combine(Cache.OutputDirectory!, artifact.FileName);
                string baseQuantName = string.IsNullOrWhiteSpace(artifact.BaseQuant)
                    ? artifact.QuantFamily
                    : artifact.BaseQuant;

                var sourcePolicy = sourceClonePolicies.GetValueOrDefault(artifact.FileName);
                string? artifactMissingManifestBaseQuantName = hasMissingManifestBaseQuantOverride
                    ? missingManifestBaseQuantName
                    : sourcePolicy?.MissingManifestBaseQuantName;
                bool artifactAllowMissingManifestTensors = allowMissingManifestTensors ||
                                                           hasMissingManifestBaseQuantOverride ||
                                                           sourcePolicy?.AllowMissingManifestTensors == true ||
                                                           !string.IsNullOrWhiteSpace(artifactMissingManifestBaseQuantName);

                AnsiConsole.Write(new Rule($"[yellow]Clone Artifact: {Markup.Escape(artifact.FileName)}[/]") { Justification = Justify.Left });

                string artifactBenchDir = Path.Combine(cloneBenchmarkRootDir, Path.GetFileNameWithoutExtension(artifact.FileName));
                string proofPath = Path.Combine(artifactBenchDir, "clone-artifact-evidence.json");
                string requestHash = await CloneArtifactEvidenceService.CreateRequestHashAsync(
                    artifact.TensorTypes, baseQuantName, artifactAllowMissingManifestTensors,
                    artifactMissingManifestBaseQuantName, MagicQuant.Runtime.RunCancellation.Token);
                var qualification = qualifiedArtifacts.GetValueOrDefault(artifact.FileName);
                requestHash = QualifiedCloneRequest.Bind(requestHash, qualification);
                if (artifact.OriginalTensorNames is { } originals)
                {
                    if (qualification != null || artifactAllowMissingManifestTensors || originals.Length == 0)
                        throw new InvalidDataException("Original groups require a complete exact-map clone.");
                    requestHash = BenchmarkEvidenceService.HashJson(new { requestHash, originals });
                }
                if (artifact.CompetitiveSourceReplay != null)
                {
                    if (qualification != null || artifactAllowMissingManifestTensors || Config.Current.Source.StrictExternalFreezeFormats ||
                        !string.Equals(artifact.CompetitiveSourceReplay.AuthoritativeSourceSha256,
                            nativeHash ??= await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(
                                baseModelGgufPath, MagicQuant.Runtime.RunCancellation.Token), StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("Competitive replay conflicts with the authoritative source or clone settings.");
                    requestHash = BenchmarkEvidenceService.HashJson(new { requestHash, artifact.CompetitiveSourceReplay });
                }
                bool artifactExists = Config.ReuseExistingFinalArtifacts && await CloneArtifactEvidenceService.CanReuseAsync(
                    outputFile, proofPath, requestHash, MagicQuant.Runtime.RunCancellation.Token);
                double buildSeconds = 0;
                if (artifactExists)
                {
                    AnsiConsole.MarkupLine($"[green]Verified existing clone GGUF build identity:[/] {Markup.Escape(outputFile)}");
                }
                else
                {
                    var buildTimer = Stopwatch.StartNew();
                    if (qualification != null)
                    {
                        await HardDeleteHelper.DeleteFileIfExistsAsync(outputFile);
                        await quantizationService.BuildQualifiedComponentArtifactAsync(artifact.TensorTypes, outputFile,
                            baseQuantName, componentInput!, qualification, MagicQuant.Runtime.RunCancellation.Token);
                    }
                    else
                    {
                        var cloneBuildResult = await cloneBuildService.BuildAsync(
                            tensorTypes: artifact.TensorTypes,
                            outputPath: outputFile,
                            baseQuantName: baseQuantName,
                            allowMissingManifestTensors: artifactAllowMissingManifestTensors,
                            missingManifestBaseQuantName: artifactMissingManifestBaseQuantName,
                            forceRebuild: true,
                            ct: MagicQuant.Runtime.RunCancellation.Token,
                            competitiveReplay: artifact.CompetitiveSourceReplay, originalNames: artifact.OriginalTensorNames);

                        cloneBuildResults[artifact.FileName] = cloneBuildResult;
                    }
                    buildSeconds = buildTimer.Elapsed.TotalSeconds;
                    string completedRequestHash = await CloneArtifactEvidenceService.CreateRequestHashAsync(
                        artifact.TensorTypes, baseQuantName, artifactAllowMissingManifestTensors,
                        artifactMissingManifestBaseQuantName, MagicQuant.Runtime.RunCancellation.Token);
                    completedRequestHash = QualifiedCloneRequest.Bind(completedRequestHash, qualification);
                    if (artifact.OriginalTensorNames is { } completedOriginals)
                        completedRequestHash = BenchmarkEvidenceService.HashJson(new { requestHash = completedRequestHash, originals = completedOriginals });
                    if (artifact.CompetitiveSourceReplay != null)
                        completedRequestHash = BenchmarkEvidenceService.HashJson(new
                        {
                            requestHash = completedRequestHash,
                            artifact.CompetitiveSourceReplay,
                        });
                    if (!string.Equals(requestHash, completedRequestHash, StringComparison.Ordinal))
                        throw new InvalidOperationException("Clone build inputs changed during quantization; no reusable build proof was recorded.");
                    await CloneArtifactEvidenceService.WriteAsync(outputFile, proofPath, requestHash,
                        MagicQuant.Runtime.RunCancellation.Token);
                }

                if (artifactExists && qualification != null)
                    await File.WriteAllTextAsync(outputFile + ".qualification.json", qualification.Write(),
                        MagicQuant.Runtime.RunCancellation.Token);

                var benchmarkBaseline = ResolveCloneBenchmarkBaseline(baseQuantName, artifact.QuantFamily);
                var quantForBenchmark = HybridQuant.CreatePureBaseline(benchmarkBaseline);

                var evaluationTimer = Stopwatch.StartNew();
                var bench = await benchmarkService.RunAllBenchmarksAsync(
                    quantConfig: quantForBenchmark,
                    modelPath: outputFile,
                    benchDir: artifactBenchDir,
                    // The carrier name does not identify the actual exact-map artifact.
                    // Even a float-carrier clone must be compared with the native logits.
                    klLogitsDir: nativeLogitsDir,
                    domainsOverride: CloneBenchmarkDomains,
                    corpusOverrides: corpusOverrides);

                var general = bench.Perplexity.TryGetValue("general", out var ppl) ? ppl : null;
                ModelResourceFootprint? footprint = null;
                string? resourceObjectiveIdentity = null;
                if (qualification != null)
                {
                    var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
                    var footprints = new MeasuredDiscoveryFootprints(objective);
                    footprint = await footprints.CaptureAsync(
                        bench.Evidence ?? throw new InvalidDataException("The qualified clone has no numerical benchmark evidence."),
                        outputFile, new GgufMetadataReader(pyManager), artifactBenchDir,
                        MagicQuant.Runtime.RunCancellation.Token);
                    if (bench.ModelSizeBytes != checked((ulong)footprint.SerializedBytes))
                        throw new InvalidDataException("The qualified clone benchmark and artifact report different serialized sizes.");
                    resourceObjectiveIdentity = objective.Identity;
                }
                else if (artifact.SourcePreservation is { } preserved)
                {
                    var ct = MagicQuant.Runtime.RunCancellation.Token;
                    var reader = new GgufMetadataReader(pyManager);
                    preservationSource ??= await reader.ReadAsync(baseModelGgufPath, artifactBenchDir, ct,
                        freezeTensorNames: preserved.ExactNames);
                    if (await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(baseModelGgufPath, ct) != nativeHash)
                        throw new InvalidDataException("The authoritative clone source changed during reconstruction.");
                    footprint = await MeasuredDiscoveryFootprints.CaptureExactSourceAsync(bench, outputFile,
                        preservationSource, preserved, reader, artifactBenchDir, ct);
                }

                records.Add(new CloneArtifactBuildRecord
                {
                    ManifestArtifact = artifact,
                    OutputPath = outputFile,
                    ActualSizeBytes = File.Exists(outputFile) ? (ulong)new FileInfo(outputFile).Length : 0UL,
                    MeasuredComponentBytes = footprint == null ? null : checked((ulong)footprint.ExcludedComponentBytes),
                    ResourceFootprint = footprint,
                    ResourceObjectiveIdentity = resourceObjectiveIdentity,
                    Kld = general?.Kld,
                    Ppl = general?.Ppl,
                    PplDeltaPercent = null,
                    ArtifactSha256 = bench.Evidence?.ModelSha256,
                    EvidenceIdentityHash = bench.Evidence?.IdentityHash,
                    BuildSeconds = buildSeconds,
                    EvaluationSeconds = evaluationTimer.Elapsed.TotalSeconds
                });
            }
        }

        ApplyCloneReferencePplDeltas(records);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await CopyModelAdjacentFilesAsync(Cache.OutputDirectory!);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await CopyImatrixArtifactsAsync(Cache.OutputDirectory!);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await sidecarService.CopyMmprojArtifactsAsync(Cache.OutputDirectory!);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await WriteCloneBenchmarkSummaryAsync(Cache.OutputDirectory!, records);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await WriteResolvedCloneConfigManifestAsync(
            outputCloneManifestPath,
            records,
            sourceClonePolicies,
            cloneBuildResults,
            missingManifestBaseQuantName,
            hasMissingManifestBaseQuantOverride);
        archivedManifestFiles.Add(MagicQuantManifestPathService.CloneBenchmarksFileName);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await new CloneReadmeGenerationService().GenerateAsync(
            Cache.OutputDirectory!,
            new DirectoryInfo(Cache.ModelDirectory!).Name,
            sourceDescription,
            !string.IsNullOrWhiteSpace(sourceRepo),
            records,
            archivedManifestFiles);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await CleanCloneExportSidecarsAsync(Cache.OutputDirectory!);

        AnsiConsole.MarkupLine("[bold green]Repository quant clone complete.[/]");
    }

    private static async Task EnsureCloneNativeBenchmarkArtifactsReadyAsync(
        BenchmarkService benchmarkService,
        HybridQuant nativeModelQuant,
        string nativeModelPath,
        string nativeBenchDir,
        string nativeLogitsDir,
        string pplCorporaDir,
        IReadOnlyDictionary<string, string>? corpusOverrides = null)
    {
        // RunAll validates content identity and reference sidecars before any reuse.
        // A directory containing old logs is not sufficient proof of compatibility.
        await benchmarkService.RunAllBenchmarksAsync(
            quantConfig: nativeModelQuant, modelPath: nativeModelPath, benchDir: nativeBenchDir,
            klLogitsDir: nativeLogitsDir, saveLogits: true, domainsOverride: CloneBenchmarkDomains,
            corpusOverrides: corpusOverrides);
        var status = ValidateCloneNativeBenchmarkEnvironment(
            nativeBenchDir: nativeBenchDir,
            nativeLogitsDir: nativeLogitsDir,
            pplCorporaDir: pplCorporaDir,
            corpusOverrides: corpusOverrides);

        if (status.IsValid)
        {
            AnsiConsole.MarkupLine("[grey]Clone native benchmark/KLD artifacts already exist and passed validation.[/]");
            return;
        }

        AnsiConsole.Write(new Rule("[yellow]Clone Native Benchmark/KLD Artifact Validation[/]") { Justification = Justify.Left });
        AnsiConsole.MarkupLine("[yellow]Clone native benchmark/KLD artifacts are missing or incomplete.[/] Regenerating required artifacts.");
        PrintCloneNativeBenchmarkEnvironmentIssues(status);

        await ForceRegenerateCloneNativeBenchmarkArtifactsAsync(
            benchmarkService: benchmarkService,
            nativeModelQuant: nativeModelQuant,
            nativeModelPath: nativeModelPath,
            nativeBenchDir: nativeBenchDir,
            nativeLogitsDir: nativeLogitsDir,
            corpusOverrides: corpusOverrides);

        status = ValidateCloneNativeBenchmarkEnvironment(
            nativeBenchDir: nativeBenchDir,
            nativeLogitsDir: nativeLogitsDir,
            pplCorporaDir: pplCorporaDir,
            corpusOverrides: corpusOverrides);

        if (!status.IsValid)
        {
            var details = string.Join(
                Environment.NewLine,
                status.MissingOrInvalidArtifacts.Select(x => $"- {x}"));

            throw new InvalidOperationException(
                "Clone native benchmark/logit generation completed, but required native benchmark artifacts are still missing or invalid. " +
                "This is fatal because every cloned non-native benchmark requires complete native KLD logits." +
                Environment.NewLine +
                details);
        }

        AnsiConsole.MarkupLine("[green]Clone native benchmark/KLD artifacts validated.[/]");
    }

    private static async Task ForceRegenerateCloneNativeBenchmarkArtifactsAsync(
        BenchmarkService benchmarkService,
        HybridQuant nativeModelQuant,
        string nativeModelPath,
        string nativeBenchDir,
        string nativeLogitsDir,
        IReadOnlyDictionary<string, string>? corpusOverrides = null)
    {
        if (Directory.Exists(nativeBenchDir))
        {
            AnsiConsole.MarkupLine(
                $"[grey]Clearing incomplete/stale clone native benchmark directory:[/] {Markup.Escape(nativeBenchDir)}");

            await BenchmarkEvidenceService.ArchiveForNativeRepairAsync(
                nativeBenchDir, MagicQuant.Runtime.RunCancellation.Token);
            Directory.Delete(nativeBenchDir, recursive: true);
        }

        Directory.CreateDirectory(nativeBenchDir);
        Directory.CreateDirectory(nativeLogitsDir);

        bool previousSuppressBenchmarkPersistence = Cache.SuppressBenchmarkPersistence;

        try
        {
            Cache.SuppressBenchmarkPersistence = true;

            await benchmarkService.RunAllBenchmarksAsync(
                quantConfig: nativeModelQuant,
                modelPath: nativeModelPath,
                benchDir: nativeBenchDir,
                klLogitsDir: nativeLogitsDir,
                saveLogits: true,
                domainsOverride: CloneBenchmarkDomains,
                corpusOverrides: corpusOverrides);
        }
        finally
        {
            Cache.SuppressBenchmarkPersistence = previousSuppressBenchmarkPersistence;
        }
    }

    private static CloneNativeBenchmarkEnvironmentStatus ValidateCloneNativeBenchmarkEnvironment(
        string nativeBenchDir,
        string nativeLogitsDir,
        string pplCorporaDir,
        IReadOnlyDictionary<string, string>? corpusOverrides = null)
    {
        var issues = new List<string>();

        if (string.IsNullOrWhiteSpace(nativeBenchDir))
            issues.Add("Clone native benchmark directory path is null/empty.");
        else if (!Directory.Exists(nativeBenchDir))
            issues.Add($"Clone native benchmark directory does not exist: {nativeBenchDir}");

        if (string.IsNullOrWhiteSpace(nativeLogitsDir))
            issues.Add("Clone native KLD logits directory path is null/empty.");
        else if (!Directory.Exists(nativeLogitsDir))
            issues.Add($"Clone native KLD logits directory does not exist: {nativeLogitsDir}");

        foreach (var domain in CloneBenchmarkDomains)
        {
            string corpus = corpusOverrides?.GetValueOrDefault(domain)
                ?? Path.Combine(pplCorporaDir, $"ppl_corpus_{domain}.txt");
            if (!File.Exists(corpus) || new FileInfo(corpus).Length == 0)
                issues.Add($"Missing or empty clone corpus for '{domain}': {corpus}");
        }

        foreach (var domain in CloneBenchmarkDomains.OrderBy(x => x, StringComparer.Ordinal))
        {
            if (!string.IsNullOrWhiteSpace(nativeBenchDir) && Directory.Exists(nativeBenchDir))
            {
                var pplLog = Path.Combine(nativeBenchDir, $"perplexity_{domain}.log");

                if (!File.Exists(pplLog))
                    issues.Add($"Missing clone native perplexity log for domain '{domain}': {pplLog}");
                else if (new FileInfo(pplLog).Length <= 0)
                    issues.Add($"Clone native perplexity log is empty for domain '{domain}': {pplLog}");
            }

            if (!string.IsNullOrWhiteSpace(nativeLogitsDir) && Directory.Exists(nativeLogitsDir))
            {
                var logitsFile = Path.Combine(nativeLogitsDir, $"kld_logits_{domain}.bin");

                if (!File.Exists(logitsFile))
                    issues.Add($"Missing clone native KLD logits for domain '{domain}': {logitsFile}");
                else if (new FileInfo(logitsFile).Length <= 0)
                    issues.Add($"Clone native KLD logits file is empty for domain '{domain}': {logitsFile}");
            }
        }

        return new CloneNativeBenchmarkEnvironmentStatus(
            IsValid: issues.Count == 0,
            MissingOrInvalidArtifacts: issues);
    }

    private static void PrintCloneNativeBenchmarkEnvironmentIssues(CloneNativeBenchmarkEnvironmentStatus status)
    {
        if (status.IsValid)
            return;

        foreach (var issue in status.MissingOrInvalidArtifacts.Take(20))
            AnsiConsole.MarkupLine($"[grey]- {Markup.Escape(issue)}[/]");

        if (status.MissingOrInvalidArtifacts.Count > 20)
        {
            AnsiConsole.MarkupLine(
                $"[grey]- ...and {status.MissingOrInvalidArtifacts.Count - 20:N0} more issue(s).[/]");
        }
    }

    private static BaselineQuants ResolveCloneBenchmarkBaseline(string? baseQuantName, string? quantFamily)
    {
        var native = BaselineQuants.GetBF16Quant();

        foreach (var raw in new[] { baseQuantName, quantFamily })
        {
            if (string.IsNullOrWhiteSpace(raw))
                continue;

            string name = raw.Trim();

            if (IsNativeBaselineName(name, native))
                return native;

            var standard = BaselineQuants.ResolveBuiltInStandardBaseline(name);
            if (standard != null)
                return standard;

            var recognized = BaselineQuants.GetAllRecognizedBaselines()
                .FirstOrDefault(x => BaselineNameMatches(x, name));

            if (recognized != null)
                return recognized;
        }

        return BaselineQuants.Q8_0;
    }

    private static bool IsNativeBaselineName(string name, BaselineQuants native)
    {
        if (string.IsNullOrWhiteSpace(name))
            return false;

        string normalized = name.Trim();

        return string.Equals(normalized, "native", StringComparison.OrdinalIgnoreCase) ||
               string.Equals(normalized, "native_source", StringComparison.OrdinalIgnoreCase) ||
               string.Equals(normalized, "source", StringComparison.OrdinalIgnoreCase) ||
               string.Equals(normalized, (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString(), StringComparison.OrdinalIgnoreCase) ||
               BaselineNameMatches(native, normalized);
    }

    private static bool BaselineNameMatches(BaselineQuants baseline, string name)
    {
        if (string.IsNullOrWhiteSpace(name))
            return false;

        string normalized = name.Trim();

        if (baseline.Names.Any(x => string.Equals(x, normalized, StringComparison.OrdinalIgnoreCase)))
            return true;

        if (string.Equals(baseline.QuantizeBaseArgumentName, normalized, StringComparison.OrdinalIgnoreCase))
            return true;

        if (string.Equals(baseline.CanonicalKey, normalized, StringComparison.OrdinalIgnoreCase))
            return true;

        if (!string.IsNullOrWhiteSpace(baseline.ShortSourceName) &&
            string.Equals(baseline.ShortSourceName, normalized, StringComparison.OrdinalIgnoreCase))
            return true;

        if (!string.IsNullOrWhiteSpace(baseline.SourceFileName) &&
            string.Equals(Path.GetFileNameWithoutExtension(baseline.SourceFileName), normalized, StringComparison.OrdinalIgnoreCase))
            return true;

        if (baseline.PrimaryTensorWeightScheme.Names.Any(x => string.Equals(x, normalized, StringComparison.OrdinalIgnoreCase)))
            return true;

        return false;
    }

    private static void ApplyCloneReferencePplDeltas(IReadOnlyList<CloneArtifactBuildRecord> records)
    {
        if (records.Count == 0)
            return;

        var reference = records.FirstOrDefault(IsCloneQ8ReferenceRecord);
        if (reference == null || !reference.Ppl.HasValue || reference.Ppl.Value <= 0d)
        {
            AnsiConsole.MarkupLine("[grey]Clone PPL delta reference unavailable; keeping any cached/source PPL delta values as-is.[/]");
            return;
        }

        double referencePpl = reference.Ppl.Value;
        foreach (var record in records)
        {
            if (record.Ppl.HasValue && record.Ppl.Value > 0d)
                record.PplDeltaPercent = FinalReleaseMetadataService.CalculatePplDeltaPercent(record.Ppl.Value, referencePpl);
        }

        AnsiConsole.MarkupLine(
            $"[grey]Clone PPL deltas calculated from final Q8 artifact:[/] {Markup.Escape(reference.ManifestArtifact.FileName)}");
    }

    private static bool IsCloneQ8ReferenceRecord(CloneArtifactBuildRecord record)
    {
        var artifact = record.ManifestArtifact;

        foreach (var raw in new[]
                 {
                     artifact.BaseQuant,
                     artifact.QuantFamily,
                     artifact.DisplayName,
                     Path.GetFileNameWithoutExtension(artifact.FileName)
                 })
        {
            if (string.IsNullOrWhiteSpace(raw))
                continue;

            if (BaselineNameMatches(BaselineQuants.Q8_0, raw.Trim()))
                return true;
        }

        return false;
    }

    private static Dictionary<string, CloneArtifactPolicy> LoadCloneArtifactPolicies(string manifestPath)
    {
        var policies = new Dictionary<string, CloneArtifactPolicy>(StringComparer.OrdinalIgnoreCase);

        if (string.IsNullOrWhiteSpace(manifestPath) || !File.Exists(manifestPath))
            return policies;

        try
        {
            var root = JsonNode.Parse(File.ReadAllText(manifestPath)) as JsonObject;
            var artifacts = TryGetProperty(root, "artifacts") as JsonArray;
            if (artifacts == null)
                return policies;

            foreach (var node in artifacts.OfType<JsonObject>())
            {
                string? fileName = TryGetString(node, "fileName");
                if (string.IsNullOrWhiteSpace(fileName))
                    continue;

                var policyNode = TryGetProperty(node, CloneTensorPolicyPropertyName) as JsonObject;
                if (policyNode == null)
                    continue;

                policies[fileName] = new CloneArtifactPolicy(
                    AllowMissingManifestTensors: TryGetBool(policyNode, "allowMissingManifestTensors"),
                    MissingManifestBaseQuantName: TryGetString(policyNode, "missingManifestBaseQuant"));
            }
        }
        catch (Exception ex)
        {
            AnsiConsole.MarkupLine($"[yellow]Clone tensor policy metadata could not be read from source manifest:[/] {Markup.Escape(ex.Message)}");
        }

        return policies;
    }

    private static async Task WriteResolvedCloneConfigManifestAsync(
        string outputCloneManifestPath,
        IReadOnlyCollection<CloneArtifactBuildRecord> records,
        IReadOnlyDictionary<string, CloneArtifactPolicy> sourcePolicies,
        IReadOnlyDictionary<string, CloneManifestTensorMapBuildResult> cloneBuildResults,
        string? cliMissingManifestBaseQuantName,
        bool hasCliMissingManifestBaseQuantOverride)
    {
        if (!File.Exists(outputCloneManifestPath))
            return;

        var root = JsonNode.Parse(await File.ReadAllTextAsync(outputCloneManifestPath)) as JsonObject;
        var artifacts = TryGetProperty(root, "artifacts") as JsonArray;
        if (root == null || artifacts == null)
            return;

        int policiesWritten = 0;
        var recordByFileName = records
            .Where(x => !string.IsNullOrWhiteSpace(x.ManifestArtifact.FileName))
            .GroupBy(x => x.ManifestArtifact.FileName, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.First(), StringComparer.OrdinalIgnoreCase);

        foreach (var artifactNode in artifacts.OfType<JsonObject>())
        {
            string? fileName = TryGetString(artifactNode, "fileName");
            if (string.IsNullOrWhiteSpace(fileName))
                continue;

            recordByFileName.TryGetValue(fileName, out var record);
            RepositoryCloneManifestService.WriteMeasuredResourceFootprint(artifactNode, record);

            cloneBuildResults.TryGetValue(fileName, out var buildResult);
            sourcePolicies.TryGetValue(fileName, out var sourcePolicy);

            bool allowMissing = buildResult?.UsedManifestSubset == true ||
                                sourcePolicy?.AllowMissingManifestTensors == true ||
                                hasCliMissingManifestBaseQuantOverride;
            string? missingBaseQuant = buildResult?.UsedManifestSubset == true
                ? buildResult.EffectiveBaseQuantName
                : hasCliMissingManifestBaseQuantOverride
                    ? cliMissingManifestBaseQuantName
                    : sourcePolicy?.MissingManifestBaseQuantName;

            if (!allowMissing && string.IsNullOrWhiteSpace(missingBaseQuant))
            {
                artifactNode.Remove(CloneTensorPolicyPropertyName);
                continue;
            }

            var policyNode = new JsonObject
            {
                ["allowMissingManifestTensors"] = allowMissing,
                ["missingManifestBaseQuant"] = string.IsNullOrWhiteSpace(missingBaseQuant) ? null : missingBaseQuant,
                ["generatedAtUtc"] = DateTimeOffset.UtcNow.ToString("O")
            };

            if (record?.ActualSizeBytes > 0)
                policyNode["actualSizeBytes"] = (long)Math.Min(record.ActualSizeBytes, long.MaxValue);

            if (buildResult?.UsedManifestSubset == true)
            {
                policyNode["missingManifestTensorCount"] = buildResult.MissingInManifest.Count;
                policyNode["missingManifestTensors"] = new JsonArray(buildResult.MissingInManifest.Select(x => JsonValue.Create(x)).ToArray<JsonNode?>());
            }
            else if (sourcePolicy?.AllowMissingManifestTensors == true || !string.IsNullOrWhiteSpace(sourcePolicy?.MissingManifestBaseQuantName))
            {
                policyNode["inheritedFromSourceManifest"] = true;
            }
            else if (hasCliMissingManifestBaseQuantOverride)
            {
                policyNode["createdFromCliOverride"] = true;
            }

            artifactNode[CloneTensorPolicyPropertyName] = policyNode;
            policiesWritten++;
        }

        await File.WriteAllTextAsync(outputCloneManifestPath, root.ToJsonString(JsonOptions));
        AnsiConsole.MarkupLine($"[green]Resolved clone config manifest updated:[/] {Markup.Escape(outputCloneManifestPath)} [grey](policies={policiesWritten:N0})[/]");
    }

    private static JsonNode? TryGetProperty(JsonObject? obj, string name)
    {
        if (obj == null)
            return null;

        foreach (var kv in obj)
        {
            if (string.Equals(kv.Key, name, StringComparison.OrdinalIgnoreCase))
                return kv.Value;
        }

        return null;
    }

    private static string? TryGetString(JsonObject obj, string name)
        => TryGetProperty(obj, name)?.GetValue<string>();

    private static bool TryGetBool(JsonObject obj, string name)
    {
        var node = TryGetProperty(obj, name);
        if (node == null)
            return false;

        try
        {
            return node.GetValue<bool>();
        }
        catch
        {
            return bool.TryParse(node.ToString(), out var value) && value;
        }
    }

    private static async Task<HashSet<string>> CopySourceManifestFilesAsync(
        string outputDirectory,
        string sourceManifestLocalPath,
        string? sourceRepo,
        string? sourceJson,
        HuggingFaceBaselineService huggingFace,
        CancellationToken ct)
    {
        string targetManifestDir = MagicQuantManifestPathService.EnsureManifestDirectory(outputDirectory);
        var copied = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (!string.IsNullOrWhiteSpace(sourceRepo))
        {
            foreach (var fileName in MagicQuantManifestPathService.KnownManifestFileNames)
            {
                if (string.Equals(fileName, MagicQuantManifestPathService.CloneBenchmarksFileName, StringComparison.OrdinalIgnoreCase))
                    continue;

                if (await TryDownloadOptionalSourceManifestFileAsync(sourceRepo.Trim(), fileName, Path.Combine(targetManifestDir, fileName), huggingFace, ct))
                    copied.Add(fileName);
            }

            return copied;
        }

        string sourceDir = Path.GetDirectoryName(sourceManifestLocalPath) ?? string.Empty;
        if (Directory.Exists(sourceDir))
        {
            foreach (var file in Directory.EnumerateFiles(sourceDir, "magicquant*.json", SearchOption.TopDirectoryOnly))
            {
                string fileName = Path.GetFileName(file);
                if (string.Equals(fileName, MagicQuantManifestPathService.CloneBenchmarksFileName, StringComparison.OrdinalIgnoreCase))
                    continue;

                File.Copy(file, Path.Combine(targetManifestDir, fileName), overwrite: true);
                copied.Add(fileName);
            }
        }

        return copied;
    }

    private static async Task<bool> TryDownloadOptionalSourceManifestFileAsync(
        string repoId,
        string fileName,
        string destinationPath,
        HuggingFaceBaselineService huggingFace,
        CancellationToken ct)
    {
        var candidates = new[]
        {
            MagicQuantManifestPathService.RelativeManifestPath(fileName),
            fileName
        };

        foreach (var candidate in candidates)
        {
            try
            {
                await huggingFace.DownloadRepositoryFileAsync(
                    repoId: repoId,
                    fileName: candidate,
                    destinationPath: destinationPath,
                    forceRedownload: true,
                    ct: ct);

                AnsiConsole.MarkupLine($"[green]Archived source manifest file:[/] {Markup.Escape(candidate)}");
                return true;
            }
            catch
            {
                // Optional source manifest sidecars may not exist, especially in older repos.
            }
        }

        AnsiConsole.MarkupLine($"[grey]Optional source manifest file unavailable:[/] {Markup.Escape(fileName)}");
        return false;
    }

    private static async Task WriteCloneBenchmarkSummaryAsync(string outputDirectory, IReadOnlyCollection<CloneArtifactBuildRecord> records)
    {
        string path = MagicQuantManifestPathService.GetManifestFilePath(outputDirectory, MagicQuantManifestPathService.CloneBenchmarksFileName);

        var payload = records
            .OrderBy(x => x.Kld ?? double.MaxValue)
            .ThenBy(x => x.ActualSizeBytes)
            .Select(x => new CloneBenchmarkCacheRow
            {
                FileName = x.ManifestArtifact.FileName,
                DisplayName = x.ManifestArtifact.DisplayName,
                Provider = x.ManifestArtifact.Provider,
                QuantFamily = x.ManifestArtifact.QuantFamily,
                BaseQuant = x.ManifestArtifact.BaseQuant,
                Kld = x.Kld,
                Ppl = x.Ppl,
                PplDeltaPercent = x.PplDeltaPercent,
                SizeBytes = x.ActualSizeBytes,
                MeasuredComponentBytes = x.MeasuredComponentBytes,
                ResourceObjectiveIdentity = x.ResourceObjectiveIdentity,
                OptimizationBytes = x.ResourceFootprint?.OptimizationBytes,
                NonComponentTensorPayloadBytes = x.ResourceFootprint?.NonComponentTensorPayloadBytes,
                SerializedOverheadBytes = x.ResourceFootprint?.SerializedOverheadBytes,
                SizeGB = x.ActualSizeBytes / 1000d / 1000d / 1000d,
                SizeGiB = x.ActualSizeBytes / 1024d / 1024d / 1024d,
                SourceKld = x.ManifestArtifact.SourceKld,
                SourcePpl = x.ManifestArtifact.SourcePpl,
                SourceSizeBytes = x.ManifestArtifact.SourceSizeBytes,
                ArtifactSha256 = x.ArtifactSha256,
                EvidenceIdentityHash = x.EvidenceIdentityHash,
                BuildSeconds = x.BuildSeconds,
                EvaluationSeconds = x.EvaluationSeconds
            })
            .ToList();

        await File.WriteAllTextAsync(path, JsonSerializer.Serialize(payload, JsonOptions));
        AnsiConsole.MarkupLine($"[green]Clone benchmark summary generated:[/] {Markup.Escape(path)}");
    }

    private static async Task CopyModelAdjacentFilesAsync(string outputDirectory)
    {
        foreach (var fileName in ModelAdjacentFiles)
        {
            string source = Path.Combine(Cache.ModelDirectory!, fileName);
            string target = Path.Combine(outputDirectory, fileName);

            if (!File.Exists(source))
                continue;

            File.Copy(source, target, overwrite: true);
            await Task.Yield();
            AnsiConsole.MarkupLine($"[green]Copied model-adjacent file:[/] {Markup.Escape(fileName)}");
        }
    }

    private static Task CopyImatrixArtifactsAsync(string outputDirectory)
    {
        if (!Cache.IsImatrixAvailable || string.IsNullOrWhiteSpace(Cache.ActiveImatrixPath))
            return Task.CompletedTask;

        string target = Path.Combine(outputDirectory, "imatrix.dat");
        File.Copy(Cache.ActiveImatrixPath!, target, overwrite: true);
        AnsiConsole.MarkupLine($"[green]Copied imatrix artifact:[/] {Markup.Escape(target)}");
        return Task.CompletedTask;
    }

    private static async Task CleanOutputDirectoryAsync(string outputDirectory, bool preserveReusableGgufs)
    {
        Directory.CreateDirectory(outputDirectory);

        foreach (var file in Directory.EnumerateFiles(outputDirectory, "*", SearchOption.TopDirectoryOnly))
        {
            if (preserveReusableGgufs &&
                string.Equals(Path.GetExtension(file), ".gguf", StringComparison.OrdinalIgnoreCase) &&
                new FileInfo(file).Length > 0)
            {
                continue;
            }

            await HardDeleteHelper.DeleteFileIfExistsAsync(file);
        }

        foreach (var directory in Directory.EnumerateDirectories(outputDirectory, "*", SearchOption.TopDirectoryOnly))
            await HardDeleteHelper.DeleteDirectoryIfExistsAsync(directory, CancellationToken.None);

        AnsiConsole.MarkupLine(preserveReusableGgufs
            ? $"[grey]Cleaned clone export metadata/non-GGUF files; preserved existing non-empty GGUFs for reuse validation:[/] {Markup.Escape(outputDirectory)}"
            : $"[grey]Cleaned clone export directory:[/] {Markup.Escape(outputDirectory)}");
    }

    private static async Task CleanCloneExportSidecarsAsync(string outputDirectory)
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
                await HardDeleteHelper.DeleteFileIfExistsAsync(file);
        }

        AnsiConsole.MarkupLine($"[grey]Cleaned clone export sidecar success/log files:[/] {Markup.Escape(outputDirectory)}");
    }

    private static async Task EnsureSqliteReadyAsync()
    {
        await using var db = new MagicQuantContext();
        await db.Database.MigrateAsync();
    }

    private static string ResolveAndValidateOutputDirectory(IReadOnlyCollection<CliArg> args)
    {
        string? explicitOutput = Get(args, "output-dir");
        string outputDir = OutputPathService.Clone(
            Cache.ModelMagicQuantDirectory!, explicitOutput, Config.OutputDirectory);
        Directory.CreateDirectory(outputDir);
        return outputDir;
    }

    private static string? Get(IReadOnlyCollection<CliArg> args, string name)
        => args.FirstOrDefault(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase))?.Value;

    private static void ShowHelp()
    {
        AnsiConsole.MarkupLine("[bold yellow]Command: clone-repository-quants[/]");
        AnsiConsole.MarkupLine("Rebuilds the final GGUF list from a MagicQuant-compatible tensor config manifest without running the discovery pipeline.");
        AnsiConsole.MarkupLine("Usage:");
        AnsiConsole.WriteLine("  mq clone-repository-quants --model-dir \"<path>\" --architecture-family \"<family>\" --source-repo \"owner/repo\" [--output-dir \"<path>\"] [--reuse-existing-final-artifacts]");
        AnsiConsole.WriteLine("  mq clone-repository-quants --model-dir \"<path>\" --architecture-family \"<family>\" --source-json \"<path-or-url>\" [--output-dir \"<path>\"] [--reuse-existing-final-artifacts]");
        AnsiConsole.MarkupLine("Options:");
        AnsiConsole.MarkupLine($"  --source-repo       Hugging Face repo containing {MagicQuantManifestPathService.RelativeManifestPath(MagicQuantManifestPathService.CloneConfigsFileName)} or legacy root {MagicQuantManifestPathService.CloneConfigsFileName}");
        AnsiConsole.MarkupLine("  --source-json       Local or http(s) path to magicquant.clone-configs.json");
        AnsiConsole.MarkupLine("  --use-imatrix       Use configured/provided imatrix for the cloned model");
        AnsiConsole.MarkupLine("  --qualified-component-gguf  Local GGUF carrying the payloads declared by component qualifications");
        AnsiConsole.MarkupLine("  --benchmark-corpus  Frozen General text corpus; both native references and candidates use these exact bytes");
        AnsiConsole.MarkupLine("  --reuse-existing-final-artifacts  Reuse matching existing GGUFs and matching clone benchmark JSON rows");
        AnsiConsole.MarkupLine("  --allow-missing-manifest-tensors  Allow clone manifests that are strict subsets of the current model tensor list; extra source tensors receive no explicit --tensor-type override and fall through to base quantization");
        AnsiConsole.MarkupLine("  --missing-manifest-base-quant <quant>  Allow strict-subset clone manifests and use this llama.cpp base quant for tensors absent from the manifest, e.g. Q8_0");
        AnsiConsole.MarkupLine("  --recheck-hardware-probe / --force-refresh-hardware-probe  Force Q8/native hardware probe and refresh the SQLite execution-plan cache");
    }

    private sealed record CloneNativeBenchmarkEnvironmentStatus(
        bool IsValid,
        IReadOnlyList<string> MissingOrInvalidArtifacts);

    private sealed record CloneArtifactPolicy(
        bool AllowMissingManifestTensors,
        string? MissingManifestBaseQuantName);

    private sealed class CloneBenchmarkCacheRow
    {
        public string FileName { get; set; } = string.Empty;
        public string DisplayName { get; set; } = string.Empty;
        public string Provider { get; set; } = string.Empty;
        public string QuantFamily { get; set; } = string.Empty;
        public string BaseQuant { get; set; } = string.Empty;
        public double? Kld { get; set; }
        public double? Ppl { get; set; }
        public double? PplDeltaPercent { get; set; }
        public ulong SizeBytes { get; set; }
        [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
        public ulong? MeasuredComponentBytes { get; set; }
        [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
        public string? ResourceObjectiveIdentity { get; set; }
        public long? OptimizationBytes { get; set; }
        public long? NonComponentTensorPayloadBytes { get; set; }
        public long? SerializedOverheadBytes { get; set; }
        public double SizeGB { get; set; }
        public double SizeGiB { get; set; }
        public double? SourceKld { get; set; }
        public double? SourcePpl { get; set; }
        public ulong? SourceSizeBytes { get; set; }
        public string? ArtifactSha256 { get; set; }
        public string? EvidenceIdentityHash { get; set; }
        public double BuildSeconds { get; set; }
        public double EvaluationSeconds { get; set; }
    }
}
