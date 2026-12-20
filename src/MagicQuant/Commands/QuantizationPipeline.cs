using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Runtime;
using MagicQuant.Services;
using MagicQuant.Services.Progress;
using MQ.DB;
using MQ.DB.Data;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Microsoft.EntityFrameworkCore;
using Spectre.Console;

namespace MagicQuant.Commands;

/// <summary>
/// Coordinates baseline learning, isolation measurements, prediction-guided selection,
/// real benchmark validation, and final export. Numerical policy lives in services.
/// </summary>
public class QuantizationPipeline : ICommand
{
    private static readonly string[] RequiredNativeKldDomains = ["general", "code", "math"];

    public async Task Run(List<CliArg> args)
    {
        if (args.Any(a => string.Equals(a.Name, "help", StringComparison.OrdinalIgnoreCase)))
        {
            ShowPipelineHelp();
            return;
        }

        string? modelDirRaw = args.FirstOrDefault(a =>
            string.Equals(a.Name, "model-dir", StringComparison.OrdinalIgnoreCase))?.Value;

        if (string.IsNullOrWhiteSpace(modelDirRaw))
            modelDirRaw = Config.Current.Paths.ModelDir;

        if (string.IsNullOrWhiteSpace(modelDirRaw))
        {
            const string msg = "[red]Error:[/] Missing required model directory. Provide [yellow]--model-dir[/] or set [yellow]paths.model_dir[/] in YAML.";
            AnsiConsole.MarkupLine(msg);
            ShowPipelineHelp();
            throw new InvalidOperationException("Missing required model directory.");
        }

        string fullModelPath = Path.GetFullPath(modelDirRaw);

        if (!Directory.Exists(fullModelPath))
        {
            string msg =
                $"[red]Error:[/] The directory [yellow]{Markup.Escape(fullModelPath)}[/] does not exist.";
            AnsiConsole.MarkupLine(msg);
            ShowPipelineHelp();
            throw new DirectoryNotFoundException($"The directory '{fullModelPath}' does not exist.");
        }

        if (!Config.ExportExternalLearnedBaselines && (Config.FreezeFormats.Length > 0 || Config.FreezeTensorNames.Length > 0))
            Console.WriteLine("Frozen tensors configured. An upstream link may differ from the measured recipe. Review local builds in the export preview.");
        InactiveMtp.Reset();
        DiscoveryDevelopment.Validate(Config.Current.Discovery);
        string? resumeDigest = Config.Current.Discovery.ResumeMeasuredFrontierSha256;
        bool resume = resumeDigest != null;
        if (resume && (resumeDigest!.Length != 64 || !resumeDigest.All(Uri.IsHexDigit) ||
            Config.Current.Discovery.ForceFreshCandidateScores || Config.Current.Discovery.DiagnoseStandaloneFinalists ||
            Config.Current.QualifiedRehearsal != null || Config.Current.Flags.ForceRefreshHardwareProbe ||
            Config.Current.Flags.ForceImatrixRebuild ||
            args.Any(a => string.Equals(a.Name, "ensure-qualified-tensor-config", StringComparison.OrdinalIgnoreCase))))
            throw new InvalidOperationException("Measured frontier resume requires a SHA-256 and cannot run fresh or diagnostic work.");

        var safeTensorFiles = Directory.GetFiles(fullModelPath, "*.safetensors", SearchOption.TopDirectoryOnly);

        if (safeTensorFiles.Length == 0)
        {
            AnsiConsole.MarkupLine(
                $"[red]Error:[/] No [yellow].safetensors[/] files found in [blue]{Markup.Escape(fullModelPath)}[/].");
            AnsiConsole.MarkupLine("[grey]Please ensure this is a valid HuggingFace model directory.[/]");
            throw new InvalidOperationException("No .safetensors files were found in the provided model directory.");
        }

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

        RuntimeSearchSpace.ResetForNewModel();
        RuntimeSearchSpace.SetImatrixAvailability(false);
        RuntimeSearchSpace.AllowHighPrecisionHybrids = Config.Current.Flags.AllowHighPrecisionHybrids;

        JsonHelper.DetectAndSetTorchType(Cache.ModelDirectory);

        if (!Directory.Exists(Cache.ModelMagicQuantDirectory))
            Directory.CreateDirectory(Cache.ModelMagicQuantDirectory);

        Cache.OutputDirectory = ResolveAndValidateOutputDirectory();

        AnsiConsole.MarkupLine("[green]✔ Model Directory Validated[/]");
        AnsiConsole.Write(new Rule("[yellow]Pipeline Configuration[/]") { Justification = Justify.Left });
        AnsiConsole.MarkupLine($"Model Path:   [blue]{Markup.Escape(Cache.ModelDirectory)}[/]");
        AnsiConsole.MarkupLine($"Work Path:    [blue]{Markup.Escape(Cache.ModelMagicQuantDirectory)}[/]");
        AnsiConsole.MarkupLine($"Export Path:  [blue]{Markup.Escape(Cache.OutputDirectory ?? "n/a")}[/]");
        AnsiConsole.MarkupLine($"Files Found:  [green]{safeTensorFiles.Length:N0}[/] safe tensors");
        AnsiConsole.MarkupLine($"Tensor Review: [cyan]{(Cache.ConfirmTensorGroupProfile ? "prompt" : "skip prompt")}[/]");
        AnsiConsole.MarkupLine($"Regex Rebucket: [cyan]{(Cache.RebucketLearnedTensorGroupsFromExistingTruth ? "enabled" : "disabled")}[/]");

        if (string.IsNullOrEmpty(Cache.LlamaBin))
            AnsiConsole.MarkupLine("[yellow]Warning:[/] Llama binaries path not set in Cache. (Did Initialization run?)");

        if (Config.Current.QualifiedRehearsal is { PrepareReferenceOnly: true } referenceRehearsal)
        {
            string nativePath = new ModelArtifactPathService().GetNativeBaseGgufPath();
            if (referenceRehearsal.PrepareAuthoritativeDigestOnly)
            {
                string receiptPath = Path.Combine(Cache.OutputDirectory!, BenchmarkEvidenceService.AuthoritativeDigestReceiptFileName);
                await BenchmarkEvidenceService.HashAuthoritativeWithReceiptAsync(nativePath, receiptPath,
                    MagicQuant.Runtime.RunCancellation.Token, requireReceipt: true);
                AnsiConsole.WriteLine("Authoritative source digest preparation completed.");
                return;
            }

            var referenceBenchmarker = new BenchmarkService(new PythonManager(Cache.MagicQuantDirectory!));
            BenchmarkService.ConfigureFixedRehearsalRoute(nativePath);
            string benchDirectory = Path.Combine(Cache.OutputDirectory!, "reference-preparation", Guid.NewGuid().ToString("N"));
            await referenceBenchmarker.PrepareFixedRehearsalReferenceAsync(nativePath, benchDirectory,
                referenceRehearsal.ReferenceLogitsDirectory, referenceRehearsal.CorpusPath, referenceRehearsal.TokenTarget,
                MagicQuant.Runtime.RunCancellation.Token);
            AnsiConsole.WriteLine("Rehearsal reference preparation completed.");
            return;
        }

        var pyManager = new PythonManager(Cache.MagicQuantDirectory!);
        string? inventoryDirectory = Config.Current.Source.TensorInventoryDirectory;
        TensorInventoryStore? inventory = null;
        IndexedTensorSource? sourceReceipt = null;

        // A prepared GGUF already exists, so indexing can establish its full
        // digest before campaign identity requests the same bytes.
        if (OperatingSystem.IsLinux() && inventoryDirectory != null && Config.Current.Source.GgufPath != null)
        {
            inventory = new TensorInventoryStore(Path.Combine(inventoryDirectory, "tensor-inventory.sqlite"));
            sourceReceipt = await RegisterSourceAsync(new ModelArtifactPathService().GetNativeBaseGgufPath(),
                inventory, inventoryDirectory);
        }

        AnsiConsole.MarkupLine("[grey]Acquiring unique model ID...[/]");
        Cache.CurrentModelId = await MagicQuantModelId.GetRunModelIdAsync(Cache.ModelDirectory);
        AnsiConsole.MarkupLine($"[green]Model ID Created/Found:[/] [cyan]{Markup.Escape(Cache.CurrentModelId)}[/]");

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        using (PipelineTrace.Begin("sqlite.campaign-initialize"))
            await EnsureSqliteReadyAsync();

        var benchmarkService = new BenchmarkService(pyManager);
        var quantizationService = new QuantizationService(benchmarkService);
        var imatrixService = new ImatrixService();

        string q8QuantizationKey = BaselineQuants.DiscoveryAnchor.Names[0];
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var bf16ModelGgufPath = await PipelineTrace.MeasureAsync("source.prepare", () => quantizationService.EnsureBaseModelFileAsync(true));
        if (inventoryDirectory != null)
        {
            inventory ??= new TensorInventoryStore(Path.Combine(inventoryDirectory, "tensor-inventory.sqlite"));
            sourceReceipt ??= await RegisterSourceAsync(bf16ModelGgufPath, inventory, inventoryDirectory);
            if (Config.Current.Source.PreferVerifiedTensorGraph)
            {
                await new DurableTensorPayloadStore(pyManager, inventory).RecoverAsync(
                    Path.Combine(inventoryDirectory, "encoded-packs"), RunCancellation.Token);
                quantizationService.ConfigureTensorGraph(inventory, sourceReceipt, inventoryDirectory);
            }
        }

        async Task<IndexedTensorSource> RegisterSourceAsync(string path, TensorInventoryStore store, string directory)
        {
            using var inventorySpan = PipelineTrace.Begin("inventory.initialize-and-index");
            var ingestion = new TensorInventoryIngestion(new GgufMetadataReader(pyManager), store);
            var receipt = await ingestion.RegisterLocalAsync(path, revision: null,
                Path.Combine(directory, "index-work"), MagicQuant.Runtime.RunCancellation.Token);
            AnsiConsole.WriteLine($"Tensor inventory registered {receipt.Tensors.Count:N0} authoritative tensors ({receipt.Sha256}).");
            return receipt;
        }

        IReadOnlyDictionary<string, string>? originalTypes = null;
        IReadOnlyCollection<string> frozenNames = [];
        ModelResourceFootprint? nativeSourceFootprint = null;
        var freezeFormats = Config.FreezeFormats;
        if (Config.HasSourcePreservation)
        {
            var source = await new GgufMetadataReader(pyManager).ReadAsync(
                bf16ModelGgufPath, new ModelArtifactPathService().GgufDir,
                MagicQuant.Runtime.RunCancellation.Token, freezeFormats: freezeFormats, fingerprintProtectedPayloads: false,
                freezeTensorNames: Config.FreezeTensorNames, readProtectedOptions: MtpSourceMigration.For(sourceReceipt?.Sha256) != null);
            originalTypes = source.TensorTypes;
            await InactiveMtp.ConfigureAsync(inventory, sourceReceipt, source, RunCancellation.Token);
            frozenNames = source.ProtectedTensors.Keys.Union(InactiveMtp.Names).ToArray();
            if (Config.FreezeTensorNames.Length > 0 && source.HasUnprotectedMultidimensionalTensors)
                nativeSourceFootprint = ModelResourceFootprint.MeasureAuthoritativeComponent(
                    new FileInfo(bf16ModelGgufPath).Length, source, Config.ExactSourceComponentTensorNames);
            AnsiConsole.WriteLine($"Source preservation protects {frozenNames.Count:N0} of {source.TensorNames.Count:N0} tensors including scale dependencies.");
            if (frozenNames.Count > 0 && !source.HasUnprotectedMultidimensionalTensors)
            {
                AnsiConsole.WriteLine("Every multidimensional source tensor is protected. Discovery has no eligible weight transformations.");
                return;
            }
        }

        var sidecarService = new ModelSidecarArtifactService(pyManager);
        if (Config.Current.QualifiedRehearsal == null)
        {
            MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
            await sidecarService.EnsureMmprojArtifactAvailableAsync();
        }

        // Review the active regex profile against the native/BF16 tensor list before
        // architecture/profile-scoped learning truth is persisted or reused. This is
        // the early "do these groups look sane?" gate for catching YAML regex mistakes.
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await new TensorGroupReviewService().ReviewNativeTensorGroupingAsync(
            quantizationService: quantizationService,
            nativeGgufPath: bf16ModelGgufPath,
            requireConfirmation: Cache.ConfirmTensorGroupProfile);

        var architectureFamilyService = new ArchitectureFamilyService(pyManager);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await architectureFamilyService.EnsureCurrentArchitectureFamilyAsync(bf16ModelGgufPath);

        var tensorGroupProfileService = new TensorGroupProfileService();
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await tensorGroupProfileService.EnsureCurrentProfileAsync();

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

        if (Config.Current.QualifiedRehearsal is { } rehearsal)
        {
            var ct = MagicQuant.Runtime.RunCancellation.Token;
            if (rehearsal.UseFixedSingleGpuRoute)
                BenchmarkService.ConfigureFixedRehearsalRoute(bf16ModelGgufPath);
            string nativePrecision = (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString();
            var calibration = await imatrixService.EnsureImatrixAsync(imatrixRequest, ct, reuseOnly: true);
            var carrier = rehearsal.ExternalRecipeCarrier is string carrierName
                ? BaselineQuants.ResolveBuiltInStandardBaseline(carrierName)
                    ?? throw new InvalidOperationException("Invalid external rehearsal carrier.")
                : BaselineQuants.DiscoveryAnchor;
            if (carrier.RequiresImatrix && !calibration.Enabled)
                throw new InvalidOperationException("The qualified rehearsal carrier requires a compatible imatrix.");
            if (!rehearsal.UseFixedSingleGpuRoute && !await benchmarkService.TryInitializeDynamicExecutionPlanFromCacheAsync(
                    q8QuantizationKey: q8QuantizationKey, nativeModelPath: bf16ModelGgufPath,
                    nativeQuantizationKey: nativePrecision, ct: ct))
                throw new InvalidOperationException("Qualified rehearsal needs a compatible existing benchmark plan.");

            var donor = rehearsal.ExternalRecipePath is string recipePath
                ? ComponentRecipeNormalization.ReadDiscoveryDonor(await File.ReadAllTextAsync(recipePath, ct))
                : null;
            var candidate = QualifiedCandidateSampleService.CreateCandidateWithRestorations(carrier,
                rehearsal.RestoreGroup is string singleGroup ? [singleGroup] : rehearsal.RestoreGroups,
                TensorWeightScheme.GetCurrentNativePrecisionScheme().Names[0]);
            var sample = new QualifiedCandidateSampleService(quantizationService, benchmarkService);
            if (rehearsal.UseAuthoritativeSourceComponent)
            {
                await sample.RunAuthoritativeAsync(candidate, nativeSourceFootprint
                        ?? throw new InvalidOperationException("Authoritative rehearsal requires a native component footprint."),
                    Cache.OutputDirectory!, rehearsal.CorpusPath, rehearsal.ReferenceLogitsDirectory,
                    rehearsal.MaximumArtifactBytes, rehearsal.MaximumOptimizationBytes, rehearsal.TokenTarget, ct);
            }
            else
            {
                var qualification = ComponentQualificationManifest.Read(await File.ReadAllTextAsync(rehearsal.QualificationPath, ct));
                await sample.RunAsync(candidate, qualification, rehearsal.ComponentGgufPath,
                    Cache.OutputDirectory!, rehearsal.CorpusPath, rehearsal.ReferenceLogitsDirectory,
                    rehearsal.MaximumArtifactBytes, rehearsal.TokenTarget, ct, donor, rehearsal.MaximumOptimizationBytes,
                    rehearsal.ReuseCompatibleMeasurement, rehearsal.RequireRetainedMeasurement);
            }
            AnsiConsole.WriteLine("Rehearsal completed with one compatible candidate measurement.");
            return;
        }

        var customBaselineService = new HuggingFaceBaselineService(pyManager);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var resolvedCustomBaselines = await customBaselineService.PrecheckAndRegisterConfiguredBaselinesAsync(authoritativePath: bf16ModelGgufPath);

        if (Config.Current.Baselines.CustomRepositories.Any(x => x.Enabled) && resolvedCustomBaselines.Count == 0)
        {
            throw new InvalidOperationException(
                "Custom baseline repositories were enabled, but no custom baselines resolved into the runtime registry.");
        }

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        string? requiredImatrix = Config.Current.Imatrix.RequiredExistingSha256;
        if (requiredImatrix == null && !resume)
            await new TargetedRelearnService().PlanConfirmAndExecuteAsync(resolvedCustomBaselines);

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var imatrixEnsureResult = await PipelineTrace.MeasureAsync("imatrix.ensure", () =>
            imatrixService.EnsureImatrixAsync(imatrixRequest,
                ct: MagicQuant.Runtime.RunCancellation.Token, reuseOnly: resume || requiredImatrix != null));
        if (requiredImatrix != null)
        {
            await ImatrixService.ValidateRequiredExistingAsync(imatrixEnsureResult, pyManager,
                MagicQuant.Runtime.RunCancellation.Token);
            if (!resume) await new TargetedRelearnService().PlanConfirmAndExecuteAsync(resolvedCustomBaselines);
        }

        if (imatrixEnsureResult.Enabled)
        {
            string canonicalPath = imatrixEnsureResult.CanonicalImatrixPath ?? "n/a";
            string rebuiltText = imatrixEnsureResult.Rebuilt ? "yes" : "no";
            AnsiConsole.MarkupLine(
                $"[green]Imatrix active:[/] {Markup.Escape(canonicalPath)} (rebuilt={rebuiltText})");
        }
        else
        {
            AnsiConsole.MarkupLine("[grey]Imatrix disabled for this run.[/]");
        }

        // Re-assert the live runtime flag from the imatrix resolution result so later phases
        // cannot accidentally inherit a stale default.
        if (BaselineQuants.DiscoveryAnchor.RequiresImatrix && !imatrixEnsureResult.Enabled)
            throw new InvalidOperationException($"Discovery anchor {BaselineQuants.DiscoveryAnchor.Names[0]} requires a usable imatrix.");

        if (BaselineQuants.HasConfiguredDiscoveryAnchor)
            AnsiConsole.MarkupLine($"[cyan]Discovery anchor:[/] {BaselineQuants.DiscoveryAnchor.Names[0]} (nominal family {BaselineQuants.DiscoveryAnchor.BitRange})");

        if (BaselineQuants.CandidateMaxBitRange is int ceiling)
            AnsiConsole.WriteLine($"Candidate family ceiling: {ceiling} bits. The selected carrier remains available.");

        RuntimeSearchSpace.SetImatrixAvailability(imatrixEnsureResult.Enabled);

        if (Cache.RebucketLearnedTensorGroupsFromExistingTruth)
        {
            await new TensorGroupRebucketService().RebucketFromExistingProfileTruthAsync();
        }

        await QuantizationService.ApplyOneBitPolicyAsync(RunCancellation.Token);
        string baseTypeName = (Cache.TorchType ?? Cache.MainTorchType.BF16).ToString();
        await RocmBackendPlanning.PrepareAsync(Config.Current.Hardware, bf16ModelGgufPath, sourceReceipt, Cache.OutputDirectory!,
            Cache.ActiveImatrixIdentityHash, q8QuantizationKey, RunCancellation.Token);
        bool loadedPlanFromCache;
        using (var planSpan = PipelineTrace.Begin("hardware.plan"))
        {
            bool fixedRoute = Config.Current.Hardware.BenchmarkFixedOffloadLayers.HasValue;
            if (fixedRoute)
                BenchmarkService.ConfigureFixedProductionRoute(bf16ModelGgufPath);
            loadedPlanFromCache = !fixedRoute && !Cache.ForceRefreshHardwareProbe &&
                                       await benchmarkService.TryInitializeDynamicExecutionPlanFromCacheAsync(
                                           q8QuantizationKey: q8QuantizationKey,
                                           nativeModelPath: bf16ModelGgufPath,
                                           nativeQuantizationKey: baseTypeName);

            if (!fixedRoute && !loadedPlanFromCache)
            {
                if (resume) throw new InvalidDataException("Saved hardware plan incompatible. No probe started during frontier resume.");
                AnsiConsole.MarkupLine($"[grey]Dynamic execution-plan cache not usable; probing {q8QuantizationKey} and the evaluation reference...[/]");
                string? retained = await quantizationService.TryFindRetainedPureProbeAsync(BaselineQuants.DiscoveryAnchor,
                    MagicQuant.Runtime.RunCancellation.Token);
                await using var q8Lease = retained == null
                    ? await quantizationService.BuildPureProbeLeaseAsync(BaselineQuants.DiscoveryAnchor)
                    : null;
                if (retained != null)
                    AnsiConsole.WriteLine("Hardware probing will reuse the exact retained standalone anchor.");
                await benchmarkService.EnsureDynamicExecutionPlanAsync(
                    q8ModelPath: retained ?? q8Lease!.GgufPath,
                    nativeModelPath: bf16ModelGgufPath,
                    q8QuantizationKey: q8QuantizationKey,
                    nativeQuantizationKey: baseTypeName,
                    forceRediscovery: Cache.ForceRefreshHardwareProbe);
            }
            planSpan?.SetOutcome(new { cacheHit = loadedPlanFromCache, fixedRoute });
        }

        bool nativeTruthAlreadyLearned =
            await quantizationService.HasNativeSourceLearnedTruthAsync();
        if (nativeTruthAlreadyLearned && loadedPlanFromCache)
        {
            AnsiConsole.MarkupLine(
                "[grey]Native-source truth already exists and dynamic plan loaded from cache.[/]");
        }
        var benchmarkRootDir = Path.Combine(Cache.ModelMagicQuantDirectory!, "Benchmarks");
        var baseBenchDir = Path.Combine(benchmarkRootDir, baseTypeName);
        var baseLogitsDir = Path.Combine(baseBenchDir, "logits");
        var pplCorporaDir = Path.Combine(benchmarkRootDir, "_ppl_corpora");

        var baseModelQuant = HybridQuant.CreatePureBaseline(BaselineQuants.GetBF16Quant());

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        if (!resume)
        {
            var providerPreparation = quantizationService.PrefetchPinnedProviderDirectoriesAsync(
                resolvedCustomBaselines, MagicQuant.Runtime.RunCancellation.Token);
            await Task.WhenAll(PrepareNativeReferenceAsync(), providerPreparation);
        }

        async Task PrepareNativeReferenceAsync()
        {
            using var referenceTrace = PipelineTrace.Begin("reference.prepare");
            await EnsureNativeBenchmarkEnvironmentReadyAsync(
                benchmarkService: benchmarkService,
                quantizationService: quantizationService,
                baseModelQuant: baseModelQuant,
                bf16ModelGgufPath: bf16ModelGgufPath,
                baseBenchDir: baseBenchDir,
                baseLogitsDir: baseLogitsDir,
                pplCorporaDir: pplCorporaDir,
                nativeTruthAlreadyLearned: nativeTruthAlreadyLearned,
                nativeSourceFootprint: nativeSourceFootprint);
        }

        var compatibilityService = new ModelCompatibilityService(pyManager);
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        await compatibilityService.RunCompatibilityCheckAsync(bf16ModelGgufPath, frozenNames);

        // Compatibility must not be allowed to silently downgrade the live policy flags for the
        // remainder of the pipeline run. Re-assert them here as a final safeguard.
        RuntimeSearchSpace.SetImatrixAvailability(imatrixEnsureResult.Enabled);
        RuntimeSearchSpace.AllowHighPrecisionHybrids = Config.Current.Flags.AllowHighPrecisionHybrids;

        OriginalGroups.Reset();
        if (Config.Current.Flags.OriginalGroupCandidates)
        {
            originalTypes ??= sourceReceipt?.Tensors.ToDictionary(t => t.Name, t => t.Type)
                ?? await quantizationService.ReadExactTensorTypesAsync(bf16ModelGgufPath, RunCancellation.Token);
            OriginalGroups.Configure(originalTypes, frozenNames,
                TReg.All.Where(g => !Cache.UnusedTensorGroups.Any(u => u.UniqueId == g.UniqueId)), true);
        }
        PrintCustomBaselineRuntimeSummary(resolvedCustomBaselines, imatrixEnsureResult.Enabled);

        void ReportOriginalChoices(string stage)
        {
            var slots = ComboLogic.GetAllowedCandidateIdsPerGroup(BaselineQuants.DiscoveryAnchor);
            foreach (var (group, choices) in TReg.All.OrderBy(g => g.UniqueId).Zip(slots))
                if (OriginalGroups.Enabled(group))
                    AnsiConsole.WriteLine($"ORG {stage} {group.Name}: {choices.Length} slots [{string.Join(",", choices)}]");
        }
        ReportOriginalChoices("before");
        var comboCountBefore = ComboCounter.CountAll();
        var totalLearnedPruningResult = new LearnedBaselinePruningResult();

        AnsiConsole.MarkupLine("[grey]Learned-baseline early pruning is disabled for this build. Startup sampling will proceed without learned-scheme candidate elimination.[/]");

        AnsiConsole.Write(new Rule("[yellow]Initial Isolation Startup Samples[/]") { Justification = Justify.Left });

        if (inventory != null)
        {
            var prior = inventory.CountEncodedPayloads();
            PipelineTrace.Event("brrr.startup-inventory", new { encodedTensors = prior.Tensors, encodedBytes = prior.Bytes });
        }

        PipelineTrace.Event("brrr.discovery-ready", new
        {
            boundary = "source-reference-hardware-and-compatibility-ready",
            configuredAnchorBitRange = Config.Current.Discovery.AnchorBitRange,
            sourceIdentity = sourceReceipt?.Sha256 ?? Cache.CurrentModelId,
            calibrationIdentity = Cache.ActiveImatrixIdentityHash,
            profileIdentity = Cache.CurrentTensorGroupProfileFingerprintHash,
            evaluationIdentity = BenchmarkService.CurrentExecutionPlanFingerprint(),

        });
        await CampaignBenchmarkCommits.RecoverAsync(RunCancellation.Token);
        PredictionGuidedSelectionResult? restored = null;
        if (resume)
        {
            var repository = new HybridBenchmarkRepository();
            if (!nativeTruthAlreadyLearned || await repository.LoadBenchmarkSnapshotAsync((TensorConfig)baseModelQuant, RunCancellation.Token) == null)
                throw new InvalidDataException("Native reference or learned truth unavailable during frontier resume.");
            restored = await MeasuredSelectionCheckpoint.ReadAsync(resumeDigest!, repository, RunCancellation.Token);
            quantizationService.RestoreMeasuredAliases(restored);
            AnsiConsole.WriteLine($"Recovered {restored.MeasuredSnapshots.Count} compatible measurements and {restored.Survivors.Count} selections.");
        }

        var isolationPlanner = new IsolationPlanningService();
        var initialPlan = isolationPlanner.BuildInitialPlan(Cache.UnusedTensorGroups);

        AnsiConsole.MarkupLine($"[grey]Queued initial startup samples:[/] [cyan]{initialPlan.TotalCount:N0}[/]");

        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        if (!resume)
        {
            var initialSummary = await quantizationService.ProcessIsolationStageAsync(
                initialPlan.Plans,
                new StageProgressOptions
                {
                    StageName = "Initial isolation startup samples",
                    Total = initialPlan.TotalCount,
                    MinimumNonSkippedSamplesBeforeEta = 2,
                    ShowEta = true,
                    CountSkippedForEta = false
                },
                RunCancellation.Token);

            AnsiConsole.MarkupLine("[bold green]Initial startup sampling complete.[/]");
            AnsiConsole.MarkupLine($"  [green]Completed:[/] {initialSummary.Completed:N0}");
            AnsiConsole.MarkupLine($"  [yellow]Skipped existing:[/] {initialSummary.Skipped:N0}");
            AnsiConsole.MarkupLine($"  [red]Failed:[/] {initialSummary.Failed:N0}");

            AnsiConsole.MarkupLine("[bold magenta]Pipeline progress:[/] startup sampling finished. Learned-baseline early pruning remains disabled for subsequent phases.");

        }

        if (!resume && Config.Current.Flags.OriginalGroupCandidates &&
            initialPlan.Plans.FirstOrDefault(p => p.Key == $"carrier-baseonly:{BaselineQuants.DiscoveryAnchor.UniqueId}") is { } anchorPlan)
            OriginalGroups.BindAnchor(anchorPlan.Quant,
                inventory, sourceReceipt);
        var isolationOptimizer = Config.Current.UsesComponentExcludedIsolationRatios
            ? new IsolationOptimizationService(checked((ulong)(nativeSourceFootprint?.ExcludedComponentBytes
                ?? throw new InvalidOperationException("Component-excluded isolation requires a verified native footprint."))))
                { Inventory = inventory, ProtectedNames = frozenNames }
            : new IsolationOptimizationService { Inventory = inventory, ProtectedNames = frozenNames };

        AnsiConsole.Write(new Rule("[yellow]Initial Probe Analysis[/]") { Justification = Justify.Left });
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var initialAnalysis = await isolationOptimizer.AnalyzeInitialIsolationProbesAsync(initialPlan);

        AnsiConsole.Write(new Rule("[yellow]Initial Probe Group Decisions[/]") { Justification = Justify.Left });
        PrintIsolationGroupDecisions(initialAnalysis.GroupDetails);

        foreach (var note in initialAnalysis.Notes)
            AnsiConsole.MarkupLine($"  [grey]- {Markup.Escape(note)}[/]");

        SearchSpaceDebugPrinter.PrintCurrentSearchSpace("Search Space After Initial Probe Analysis");

        AnsiConsole.Write(new Rule("[yellow]Continuation Isolation Samples[/]") { Justification = Justify.Left });

        AnsiConsole.MarkupLine($"[grey]Groups continuing after early probe:[/] [cyan]{initialAnalysis.GroupsToContinue.Count:N0}[/]");

        var continuationPlan = isolationPlanner.BuildContinuationPlan(
            initialAnalysis.GroupsToContinue,
            Cache.UnusedTensorGroups);

        if (!resume && continuationPlan.TotalCount > 0)
        {
            AnsiConsole.MarkupLine($"[grey]Queued continuation samples:[/] [cyan]{continuationPlan.TotalCount:N0}[/]");

            var continuationSummary = await quantizationService.ProcessIsolationStageAsync(
                continuationPlan.Plans,
                new StageProgressOptions
                {
                    StageName = "Continuation isolation samples",
                    Total = continuationPlan.TotalCount,
                    MinimumNonSkippedSamplesBeforeEta = 2,
                    ShowEta = true,
                    CountSkippedForEta = false
                },
                RunCancellation.Token);

            AnsiConsole.MarkupLine("[bold green]Continuation sampling complete.[/]");
            AnsiConsole.MarkupLine($"  [green]Completed:[/] {continuationSummary.Completed:N0}");
            AnsiConsole.MarkupLine($"  [yellow]Skipped existing:[/] {continuationSummary.Skipped:N0}");
            AnsiConsole.MarkupLine($"  [red]Failed:[/] {continuationSummary.Failed:N0}");
        }
        else if (!resume)
        {
            AnsiConsole.MarkupLine("[grey]No continuation samples were required after smallest-first gating.[/]");
        }

        if (DiscoveryDevelopment.Stop("isolation")) return;

        var mergedPlan = initialPlan.MergeWith(continuationPlan);

        var archivalGroupIds = TReg.All
            .Where(x => !Cache.UnusedTensorGroups.Any(u => u.UniqueId == x.UniqueId))
            .Select(x => x.UniqueId)
            .Except(initialAnalysis.GroupsToContinue)
            .OrderBy(x => x)
            .ToList();

        SearchSpaceDebugPrinter.PrintCurrentSearchSpace("Search Space Before Final Isolation Optimization");

        AnsiConsole.Write(new Rule("[yellow]Final Isolation Optimization[/]") { Justification = Justify.Left });
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var isolationResult = await isolationOptimizer.AnalyzeAndApplyFinalAsync(mergedPlan);

        SearchSpaceDebugPrinter.PrintCurrentSearchSpace("Search Space After Final Isolation Optimization");

        foreach (var gd in isolationResult.GroupDetails.OrderBy(x => x.GroupName))
        {
            AnsiConsole.Write(
                new Rule($"[yellow]Isolation Group: {Markup.Escape(gd.GroupName)}[/]")
                {
                    Justification = Justify.Left
                });

            AnsiConsole.MarkupLine($"[green]Best savings:[/] {gd.BestReductionRatio:P2}");
            AnsiConsole.MarkupLine($"[green]Winning candidate:[/] {Markup.Escape(gd.WinningCandidate ?? "n/a")}");
            AnsiConsole.MarkupLine($"[green]Explicit quant banned:[/] {(gd.ExplicitQuantBanned ? "[red]yes[/]" : "[green]no[/]")}");
            AnsiConsole.MarkupLine($"[green]BF16 suppressed:[/] {(gd.Bf16Suppressed ? "[yellow]yes[/]" : "[green]no[/]")}");

            foreach (var line in gd.Candidates)
                AnsiConsole.MarkupLine($"  [grey]- {Markup.Escape(line)}[/]");
        }

        if (!resume)
        {
            ReportOriginalChoices("after");
            var comboCountAfterRulePruning = ComboCounter.CountAll();
            AnsiConsole.WriteLine($"Before materialization: {comboCountAfterRulePruning:N0} combinations");

            var dbService = new QuantDatabaseService();
            MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
            await dbService.InitializeAsync(ct: MagicQuant.Runtime.RunCancellation.Token);

            // The old MDA/predicted-size ceiling pass is intentionally removed.
            // DuckDB now stays as the allowed candidate universe, and the rank-safe
            // isolation predictor chooses which candidates deserve real validation.
            long predictedSizePruned = 0;
            long highPrecisionPruned = await dbService.PruneHighPrecisionHybridCandidatesAsync();

            AnsiConsole.MarkupLine($"[green]Learned-baseline eliminations:[/] {totalLearnedPruningResult.GroupCandidateEliminations:N0} [grey](early pruning disabled)[/]");
            AnsiConsole.MarkupLine($"[green]Baselines skipped without learned rows:[/] {totalLearnedPruningResult.BaselinesSkippedWithoutLearnedRows:N0} [grey](early pruning disabled)[/]");
            AnsiConsole.MarkupLine($"[green]Groups reduced to explicit-banned->{BaselineQuants.DiscoveryAnchor.Names[0]}-fallback:[/] {isolationResult.ExplicitQuantBannedGroups:N0}");
            AnsiConsole.MarkupLine($"[green]BF16-suppressed groups:[/] {isolationResult.Bf16SuppressedGroups:N0}");
            AnsiConsole.MarkupLine($"[green]Hard damage eliminations:[/] {isolationResult.HardDamageEliminations:N0}");
            AnsiConsole.MarkupLine($"[green]Dominance eliminations:[/] {isolationResult.DominatedGroupCandidatesBanned:N0}");
            AnsiConsole.MarkupLine($"[green]Bad trade eliminations:[/] {isolationResult.BadTradeEliminations:N0}");
            AnsiConsole.MarkupLine($"[green]Synergy second-chance reinstatements:[/] {isolationResult.SynergySecondChanceReinstatements:N0}");
            AnsiConsole.MarkupLine($"[green]Final KLD cleanup eliminations:[/] {isolationResult.FinalKldCleanupEliminations:N0}");
            AnsiConsole.MarkupLine($"[green]Disabled combination baselines:[/] {isolationResult.DisabledBaselines:N0}");
            AnsiConsole.MarkupLine($"[green]Combination count before pruning:[/] {comboCountBefore:N0}");
            AnsiConsole.MarkupLine($"[green]Combination count after rule pruning:[/] {comboCountAfterRulePruning:N0}");
            AnsiConsole.MarkupLine($"[green]Predicted-size combo removals:[/] {predictedSizePruned:N0} [grey](obsolete MDA ceiling pruning removed)[/]");
            AnsiConsole.MarkupLine($"[green]Late-stage high-precision combo removals:[/] {highPrecisionPruned:N0}");

            foreach (var note in isolationResult.Notes)
                AnsiConsole.MarkupLine($"  [grey]- {Markup.Escape(note)}[/]");

            long finalRemainingCombinationCount = await dbService.GetRemainingCombinationCountAsync();

            AnsiConsole.MarkupLine($"[green]Final surviving combinations after stage-1 pruning:[/] {finalRemainingCombinationCount:N0}");

        }

        if (DiscoveryDevelopment.Stop("pruning")) return;

        AnsiConsole.Write(new Rule("[yellow]Archival Isolation Coverage[/]") { Justification = Justify.Left });

        var archivalCoveragePlan = isolationPlanner.BuildArchivalCoveragePlan(
            groupIdsToArchive: archivalGroupIds,
            existingPlanKeys: mergedPlan.Plans.Select(x => x.Key),
            missingTensorGroups: Cache.UnusedTensorGroups);

        var activeGroupsForExact = TReg.All.Where(OriginalGroups.Enabled).ToList();
        foreach (var group in activeGroupsForExact)
        {
            var additional = OriginalGroups.DistinctExactChoices(group).ToList();
            AnsiConsole.WriteLine($"ORG {group.Name}: native anchor shared={OriginalGroups.IsAnchor(group, BaselineQuants.OriginalGroupId)}, distinct isolation={string.Join(",", additional.Select(x => x.Names[0]))}");
            foreach (var choice in additional)
            {
                archivalCoveragePlan.Plans.Add(new RequiredSamplePlan
                {
                    Kind = RequiredSampleKind.GroupIsolationContinuation,
                    Key = $"exact:{group.UniqueId}:{choice.UniqueId}", TargetGroupId = group.UniqueId,
                    TestedBaselineId = BaselineQuants.DiscoveryAnchor.UniqueId, TestedCandidateId = choice.UniqueId,
                    TestedCandidateCanonicalKey = choice.CanonicalKey,
                    Quant = OriginalGroups.Isolation(activeGroupsForExact, group, choice)
                });
                archivalCoveragePlan.GroupIsolationCount++;
            }
        }

        var archivalCoverageGroups = archivalCoveragePlan.Plans
            .Where(x => x.TargetGroupId.HasValue)
            .Select(x => x.TargetGroupId!.Value)
            .Distinct()
            .Count();

        AnsiConsole.MarkupLine($"[grey]Groups queued for archival coverage:[/] [cyan]{archivalCoverageGroups:N0}[/]");
        AnsiConsole.MarkupLine($"[grey]Non-continuing groups targeted for archival fill:[/] [cyan]{archivalGroupIds.Count:N0}[/]");
        AnsiConsole.MarkupLine("[grey]This pass does not feed current-run pruning; it only fills missing isolated-sample coverage in the database for groups that were fixed/collapsed out of combo exploration.[/]");

        if (!resume && archivalCoveragePlan.TotalCount > 0)
        {
            AnsiConsole.MarkupLine($"[grey]Queued archival isolation samples:[/] [cyan]{archivalCoveragePlan.TotalCount:N0}[/]");

            var archivalCoverageSummary = await quantizationService.ProcessIsolationStageAsync(
                archivalCoveragePlan.Plans,
                new StageProgressOptions
                {
                    StageName = "Archival isolation coverage samples",
                    Total = archivalCoveragePlan.TotalCount,
                    MinimumNonSkippedSamplesBeforeEta = 2,
                    ShowEta = true,
                    CountSkippedForEta = false
                },
                RunCancellation.Token);

            AnsiConsole.MarkupLine("[bold green]Archival isolation coverage complete.[/]");
            AnsiConsole.MarkupLine($"  [green]Completed:[/] {archivalCoverageSummary.Completed:N0}");
            AnsiConsole.MarkupLine($"  [yellow]Skipped existing:[/] {archivalCoverageSummary.Skipped:N0}");
            AnsiConsole.MarkupLine($"  [red]Failed:[/] {archivalCoverageSummary.Failed:N0}");
        }
        else if (!resume)
        {
            AnsiConsole.MarkupLine("[grey]No archival isolation coverage samples were required.[/]");
        }

        if (DiscoveryDevelopment.Stop("archive")) return;

        object? requestedQualification = null;
        string? qualificationKey = args.FirstOrDefault(a =>
            string.Equals(a.Name, "ensure-qualified-tensor-config", StringComparison.OrdinalIgnoreCase))?.Value;
        if (qualificationKey != null)
        {
            var config = TensorConfigIdentity.ParseKey(qualificationKey);
            var candidate = (HybridQuant)config;
            var ct = MagicQuant.Runtime.RunCancellation.Token;
            var identity = await quantizationService.ResolveBenchmarkIdentityAsync(candidate, ct);
            if (TensorConfigIdentity.IsPureBaseline(config) || identity.BenchmarkId == null)
                throw new InvalidOperationException("The qualified candidate must have an existing hybrid benchmark in this discovery cohort.");

            var outcome = await quantizationService.ProcessHybridQuantAsync(candidate, ct: ct);
            if (outcome == SampleProcessState.Failed)
                throw new InvalidOperationException("The qualified candidate did not produce a usable benchmark.");
            var snapshot = await new HybridBenchmarkRepository().LoadBenchmarkSnapshotAsync(config, ct)
                ?? throw new InvalidDataException("The requested qualification candidate has no compatible measurement.");
            var standalone = await quantizationService.RebuildAndMeasureFinalistAsync(snapshot, ct);
            requestedQualification = new
            {
                Key = qualificationKey,
                Measurement = snapshot.EvidenceIdentityHash,
                CandidateKld = snapshot.Kld,
                StandaloneEvidence = standalone.Evidence,
                StandaloneGeneral = standalone.Perplexity["general"],
            };
            AnsiConsole.WriteLine($"Requested qualification candidate {qualificationKey}: {outcome}, independently measured.");
        }

        var finalIsolationManifestPlan = mergedPlan.MergeWith(archivalCoveragePlan);

        ulong nearBaselineExcludedBytes = Config.Current.UsesComponentExcludedCandidateGrowth
            ? checked((ulong)(nativeSourceFootprint?.ExcludedComponentBytes
                ?? throw new InvalidOperationException("Component-excluded near-baseline growth requires a verified native footprint.")))
            : 0;
        var survivalPipeline = new CombinationSurvivalPipelineService(quantizationService, nearBaselineExcludedBytes,
            checked((ulong)(nativeSourceFootprint?.ExcludedComponentBytes ?? 0)));
        MagicQuant.Runtime.RunCancellation.Token.ThrowIfCancellationRequested();
        var finalizationResult = await PipelineTrace.MeasureAsync("selection.and-export", () => survivalPipeline.RunAsync(
            isolationSamplePlan: finalIsolationManifestPlan,
            isolationOptimizationResult: isolationResult, restored: restored,
            ct: MagicQuant.Runtime.RunCancellation.Token));

        if (Config.Current.Discovery.StopAfter != null) return;
        if (requestedQualification != null)
            await BenchmarkEvidenceService.AtomicWriteAsync(
                Path.Combine(Cache.OutputDirectory!, "magicquant-manifest", "magicquant.requested-qualification.json"),
                requestedQualification, MagicQuant.Runtime.RunCancellation.Token);

        AnsiConsole.Write(new Rule("[yellow]Export Summary[/]") { Justification = Justify.Left });
        AnsiConsole.MarkupLine($"[green]Export directory:[/] [blue]{Markup.Escape(Cache.OutputDirectory ?? "n/a")}[/]");
        AnsiConsole.MarkupLine($"[green]Final brutal survivors:[/] [cyan]{finalizationResult.BrutalSurvivors.Count:N0}[/]");
        AnsiConsole.MarkupLine($"[green]Selected survivors:[/] [cyan]{finalizationResult.SelectedRows.Count(x => x.Enabled):N0}[/]");
        AnsiConsole.MarkupLine($"[green]Exported/linkable artifacts:[/] [cyan]{finalizationResult.ExportedArtifacts.Count:N0}[/]");
    }

    private static async Task EnsureNativeBenchmarkEnvironmentReadyAsync(
        BenchmarkService benchmarkService,
        QuantizationService quantizationService,
        HybridQuant baseModelQuant,
        string bf16ModelGgufPath,
        string baseBenchDir,
        string baseLogitsDir,
        string pplCorporaDir,
        bool nativeTruthAlreadyLearned,
        ModelResourceFootprint? nativeSourceFootprint)
    {
        var status = ValidateNativeBenchmarkEnvironment(
            baseBenchDir: baseBenchDir,
            baseLogitsDir: baseLogitsDir,
            pplCorporaDir: pplCorporaDir,
            requiredDomains: RequiredNativeKldDomains);

        bool mustRegenerateNativeBenchmarkArtifacts =
            !status.IsValid;

        if (mustRegenerateNativeBenchmarkArtifacts)
        {
            AnsiConsole.Write(new Rule("[yellow]Native BF16 Benchmark/KLD Artifact Validation[/]") { Justification = Justify.Left });

            AnsiConsole.MarkupLine("[yellow]Native BF16 benchmark/KLD artifacts are missing or incomplete.[/] Regenerating required artifacts.");

            PrintNativeBenchmarkEnvironmentIssues(status);

            await ForceRegenerateNativeBenchmarkArtifactsAsync(
                benchmarkService: benchmarkService,
                baseModelQuant: baseModelQuant,
                bf16ModelGgufPath: bf16ModelGgufPath,
                baseBenchDir: baseBenchDir,
                baseLogitsDir: baseLogitsDir);

            status = ValidateNativeBenchmarkEnvironment(
                baseBenchDir: baseBenchDir,
                baseLogitsDir: baseLogitsDir,
                pplCorporaDir: pplCorporaDir,
                requiredDomains: RequiredNativeKldDomains);

            if (!status.IsValid)
            {
                var details = string.Join(
                    Environment.NewLine,
                    status.MissingOrInvalidArtifacts.Select(x => $"- {x}"));

                throw new InvalidOperationException(
                    "Native BF16 benchmark/logit generation completed, but required native benchmark artifacts are still missing or invalid. " +
                    "This is fatal because every non-base benchmark requires complete native KLD logits." +
                    Environment.NewLine +
                    details);
            }

            AnsiConsole.MarkupLine("[green]Native BF16 benchmark/KLD artifacts validated.[/]");
        }
        else
        {
            AnsiConsole.MarkupLine("[grey]Native BF16 benchmark/KLD artifacts already exist and passed validation.[/]");
        }

        // Disk artifact validation is not enough. Native tensor learning is tied to the
        // persisted TensorCombo/AiBenchmark identity. The repair path above may run in
        // transient mode so it can regenerate logits even when stale DB truth exists; after
        // the artifacts are valid, explicitly hydrate/validate the SQLite benchmark row
        // from those artifacts before native-source learning tries to attach to it.
        await EnsureNativeBenchmarkDbTruthAsync(
            benchmarkService: benchmarkService,
            baseModelQuant: baseModelQuant,
            bf16ModelGgufPath: bf16ModelGgufPath,
            baseBenchDir: baseBenchDir,
            baseLogitsDir: baseLogitsDir,
            nativeSourceFootprint: nativeSourceFootprint);

        if (!nativeTruthAlreadyLearned)
        {
            await quantizationService.LearnNativeSourceTruthAsync(bf16ModelGgufPath);
        }
        else
        {
            AnsiConsole.MarkupLine(
                "[grey]Skipping native-source tensor relearn because learned native-source truth already exists.[/]");
        }
    }

    private static async Task EnsureNativeBenchmarkDbTruthAsync(
        BenchmarkService benchmarkService,
        HybridQuant baseModelQuant,
        string bf16ModelGgufPath,
        string baseBenchDir,
        string baseLogitsDir,
        ModelResourceFootprint? nativeSourceFootprint)
    {
        bool previousSuppressBenchmarkPersistence = Cache.SuppressBenchmarkPersistence;

        try
        {
            Cache.SuppressBenchmarkPersistence = false;

            var benchmark = await benchmarkService.RunAllBenchmarksAsync(
                quantConfig: baseModelQuant,
                modelPath: bf16ModelGgufPath,
                benchDir: baseBenchDir,
                klLogitsDir: baseLogitsDir,
                saveLogits: true,
                domainsOverride: RequiredNativeKldDomains);

            if (nativeSourceFootprint != null)
            {
                var receipt = SourcePreservationResourceReceipt.FromAuthoritativeMeasurement(benchmark, nativeSourceFootprint);
                await BenchmarkEvidenceService.AtomicWriteAsync(
                    Path.Combine(baseBenchDir, SourcePreservationResourceReceipt.FileName), receipt,
                    MagicQuant.Runtime.RunCancellation.Token);
            }

            AnsiConsole.MarkupLine("[grey]Native BF16 benchmark DB truth hydrated/validated.[/]");
        }
        finally
        {
            Cache.SuppressBenchmarkPersistence = previousSuppressBenchmarkPersistence;
        }
    }

    private static async Task ForceRegenerateNativeBenchmarkArtifactsAsync(
        BenchmarkService benchmarkService,
        HybridQuant baseModelQuant,
        string bf16ModelGgufPath,
        string baseBenchDir,
        string baseLogitsDir)
    {
        if (Directory.Exists(baseBenchDir) && Config.Current.Hardware.BenchmarkPacedReadLibrary == null)
        {
            await BenchmarkEvidenceService.ArchiveForNativeRepairAsync(baseBenchDir, MagicQuant.Runtime.RunCancellation.Token);
            AnsiConsole.MarkupLine(
                $"[grey]Clearing incomplete/stale native benchmark directory:[/] {Markup.Escape(baseBenchDir)}");

            Directory.Delete(baseBenchDir, recursive: true);
        }

        Directory.CreateDirectory(baseBenchDir);
        Directory.CreateDirectory(baseLogitsDir);

        bool previousSuppressBenchmarkPersistence = Cache.SuppressBenchmarkPersistence;

        try
        {
            // Repair native files without writing learning truth until all required
            // domains/references have completed and the normal hydration pass verifies them.
            Cache.SuppressBenchmarkPersistence = true;

            await benchmarkService.RunAllBenchmarksAsync(
                quantConfig: baseModelQuant,
                modelPath: bf16ModelGgufPath,
                benchDir: baseBenchDir,
                klLogitsDir: baseLogitsDir,
                saveLogits: true,
                domainsOverride: RequiredNativeKldDomains);
        }
        finally
        {
            Cache.SuppressBenchmarkPersistence = previousSuppressBenchmarkPersistence;
        }
    }

    private static NativeBenchmarkEnvironmentStatus ValidateNativeBenchmarkEnvironment(
        string baseBenchDir,
        string baseLogitsDir,
        string pplCorporaDir,
        IReadOnlyCollection<string> requiredDomains)
    {
        var issues = new List<string>();

        if (string.IsNullOrWhiteSpace(baseBenchDir))
        {
            issues.Add("Native benchmark directory path is null/empty.");
        }
        else if (!Directory.Exists(baseBenchDir))
        {
            issues.Add($"Native benchmark directory does not exist: {baseBenchDir}");
        }

        if (string.IsNullOrWhiteSpace(baseLogitsDir))
        {
            issues.Add("Native KLD logits directory path is null/empty.");
        }
        else if (!Directory.Exists(baseLogitsDir))
        {
            issues.Add($"Native KLD logits directory does not exist: {baseLogitsDir}");
        }

        if (string.IsNullOrWhiteSpace(pplCorporaDir))
        {
            issues.Add("_ppl_corpora directory path is null/empty.");
        }
        else if (!Directory.Exists(pplCorporaDir))
        {
            issues.Add($"_ppl_corpora directory does not exist: {pplCorporaDir}");
        }
        else if (!Directory.EnumerateFiles(pplCorporaDir, "*", SearchOption.AllDirectories).Any())
        {
            issues.Add($"_ppl_corpora directory exists but contains no files: {pplCorporaDir}");
        }

        foreach (var domain in requiredDomains.OrderBy(x => x, StringComparer.Ordinal))
        {
            if (!string.IsNullOrWhiteSpace(baseBenchDir) && Directory.Exists(baseBenchDir))
            {
                var pplLog = Path.Combine(baseBenchDir, $"perplexity_{domain}.log");

                if (!File.Exists(pplLog))
                {
                    issues.Add($"Missing native BF16 perplexity log for domain '{domain}': {pplLog}");
                }
                else if (new FileInfo(pplLog).Length <= 0)
                {
                    issues.Add($"Native BF16 perplexity log is empty for domain '{domain}': {pplLog}");
                }
            }

            if (!string.IsNullOrWhiteSpace(baseLogitsDir) && Directory.Exists(baseLogitsDir))
            {
                var logitsFile = Path.Combine(baseLogitsDir, $"kld_logits_{domain}.bin");

                if (!File.Exists(logitsFile))
                {
                    issues.Add($"Missing native KLD logits for domain '{domain}': {logitsFile}");
                }
                else if (new FileInfo(logitsFile).Length <= 0)
                {
                    issues.Add($"Native KLD logits file is empty for domain '{domain}': {logitsFile}");
                }
            }
        }

        return new NativeBenchmarkEnvironmentStatus(
            IsValid: issues.Count == 0,
            MissingOrInvalidArtifacts: issues);
    }

    private static void PrintNativeBenchmarkEnvironmentIssues(NativeBenchmarkEnvironmentStatus status)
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

    private sealed record NativeBenchmarkEnvironmentStatus(
        bool IsValid,
        IReadOnlyList<string> MissingOrInvalidArtifacts);

    private static void PrintIsolationGroupDecisions(IEnumerable<IsolationGroupDecision> decisions)
    {
        foreach (var gd in decisions.OrderBy(x => x.GroupName))
        {
            AnsiConsole.Write(
                new Rule($"[yellow]Isolation Group: {Markup.Escape(gd.GroupName)}[/]")
                {
                    Justification = Justify.Left
                });

            AnsiConsole.MarkupLine($"[green]Best savings:[/] {gd.BestReductionRatio:P2}");
            AnsiConsole.MarkupLine($"[green]Winning candidate:[/] {Markup.Escape(gd.WinningCandidate ?? "n/a")}");
            AnsiConsole.MarkupLine($"[green]Explicit quant banned:[/] {(gd.ExplicitQuantBanned ? "[red]yes[/]" : "[green]no[/]")}");
            AnsiConsole.MarkupLine($"[green]BF16 suppressed:[/] {(gd.Bf16Suppressed ? "[yellow]yes[/]" : "[green]no[/]")}");

            foreach (var line in gd.Candidates)
                AnsiConsole.MarkupLine($"  [grey]- {Markup.Escape(line)}[/]");
        }
    }

    private static void PrintCustomBaselineRuntimeSummary(
        IReadOnlyCollection<ResolvedCustomBaselineSpec> resolvedCustomBaselines,
        bool hasUsableImatrix)
    {
        AnsiConsole.Write(new Rule("[yellow]Custom Baseline Runtime Summary[/]") { Justification = Justify.Left });

        var learning = BaselineQuants.GetLearningBaselines(hasUsableImatrix);
        var carriers = BaselineQuants.GetCombinationCarrierBaselines(hasUsableImatrix);
        var explicitCandidates = BaselineQuants.GetGroupCombinationCandidates(hasUsableImatrix, Config.Current.Flags.AllowHighPrecisionHybrids);

        AnsiConsole.MarkupLine($"[grey]Learning baselines in runtime registry:[/] [cyan]{learning.Count:N0}[/]");
        AnsiConsole.MarkupLine($"[grey]Combination carriers in runtime registry:[/] [cyan]{carriers.Count:N0}[/]");
        AnsiConsole.MarkupLine($"[grey]Explicit group candidates in runtime registry:[/] [cyan]{explicitCandidates.Count:N0}[/]");

        if (resolvedCustomBaselines.Count == 0)
        {
            AnsiConsole.MarkupLine("[grey]No custom baselines were resolved for this run.[/]");
            return;
        }

        AnsiConsole.MarkupLine($"[green]Custom baselines registered:[/] [cyan]{resolvedCustomBaselines.Count:N0}[/]");

        foreach (var custom in resolvedCustomBaselines.OrderBy(x => x.DynamicBaselineId))
        {
            bool inLearning = learning.Any(x => x.UniqueId == custom.DynamicBaselineId);
            bool inCarriers = carriers.Any(x => x.UniqueId == custom.DynamicBaselineId);
            bool inExplicit = explicitCandidates.Any(x => x.UniqueId == custom.DynamicBaselineId);

            string revision = string.IsNullOrWhiteSpace(custom.Revision) ? "main" : custom.Revision;
            AnsiConsole.MarkupLine(
                $"  [cyan]{custom.DynamicBaselineId}[/] [yellow]{Markup.Escape(custom.DisplayName)}[/] family={Markup.Escape(custom.BaselineFamily)} file={Markup.Escape(custom.SourceFileName)} revision={Markup.Escape(revision)} learning={inLearning} carrier={inCarriers} explicit={inExplicit}");
        }
    }

    private void ShowPipelineHelp()
    {
        AnsiConsole.MarkupLine("[bold yellow]Command: pipeline (legacy alias: evolution)[/]");
        AnsiConsole.WriteLine("Runs the full quantization search on a target model, then uses rank-safe isolation prediction to choose validated final hybrids.");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[bold]Usage:[/]");
        AnsiConsole.WriteLine("  mq pipeline --model-dir \"<path>\" [options]");
        AnsiConsole.WriteLine("  mq pipeline --config \"./config.default.yaml\"");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[bold]Arguments:[/]");
        AnsiConsole.MarkupLine("  [green]--model-dir[/]    Path to the model directory containing .safetensors files (Optional if set in YAML)");
        AnsiConsole.MarkupLine("  [green]--magic-quant-root[/]    Isolated runtime root containing MagicQuant_SQLite.db and shared runtime assets (Optional)");
        AnsiConsole.MarkupLine("  [green]--recheck-hardware-probe[/]    Force the hardware probe and update the cached plan in SQLite (Optional)");
        AnsiConsole.WriteLine("  --anchor-bit-range <family> or --anchor-baseline <name>   Select an opt-in discovery anchor.");
        AnsiConsole.WriteLine("  --candidate-max-bit-range <family>   Override the ordinary candidate family ceiling.");
        AnsiConsole.WriteLine("  --ensure-qualified-tensor-config <key>   Ensure a retained hybrid has compatible benchmark evidence before final selection.");
        AnsiConsole.WriteLine("  --source-gguf <path>   Use a prepared GGUF as construction and evaluation source.");
        AnsiConsole.WriteLine("  --freeze-formats <types>   Preserve GGUF formats and their companion scales, comma separated.");
        AnsiConsole.MarkupLine("  [green]--use-imatrix[/]    Enable imatrix acquisition/build and allow imatrix-required search candidates (Optional)");
        AnsiConsole.MarkupLine("  [green]--no-original-group-candidates[/]    Disable exact source group choices (ORG)");
        AnsiConsole.MarkupLine("  [green]--allow-high-precision-hybrids[/]    Keep BF16/F16 explicit group candidates in final surviving combos (Optional, default false)");
        AnsiConsole.MarkupLine("  [green]--imatrix-force-rebuild[/]    Delete/rebuild canonical imatrix artifacts before run (Optional)");
        AnsiConsole.MarkupLine("  [green]--imatrix-url[/]    HTTPS URL for direct imatrix artifact download (Optional)");
        AnsiConsole.MarkupLine("  [green]--imatrix-dataset-repo[/]    Hugging Face dataset repo ID for imatrix generation (Optional)");
        AnsiConsole.MarkupLine("  [green]--imatrix-dataset-split[/]    Dataset split for HF/local dataset source metadata/build (Optional)");
        AnsiConsole.MarkupLine("  [green]--imatrix-dataset-config[/]    Optional dataset config name for HF datasets (Optional)");
        AnsiConsole.MarkupLine("  [green]--imatrix-dataset-local-file[/]    Full path to local .json/.jsonl dataset source (Optional)");
        AnsiConsole.MarkupLine("  [green]--selection-near-baseline-max-size-growth-percent[/]    Phase-2 size premium for replacing a smaller/higher-damage anchor (Optional; default = 1.0)");
        AnsiConsole.MarkupLine("  [green]--selection-interior-window-fractions[/]    Comma-separated phase-3 interior windows, e.g. 0.35,0.35 (Optional)");
        AnsiConsole.MarkupLine("  [green]--prediction-bit-stress-threshold-candidates[/]    Comma-separated interaction-fit thresholds, e.g. 4,5,6,7,8,9,10,11,12 (Optional)");
        AnsiConsole.MarkupLine("  [green]--output-dir[/]    Final export/output directory for selected survivor artifacts (Optional; default = <model>/MagicQuant/Final_Outputs)");
        AnsiConsole.MarkupLine("  [green]--output-name-prefix[/]    Output filename prefix for exported GGUF files (Optional; default = Model)");
        AnsiConsole.MarkupLine("  [green]--reuse-existing-final-artifacts[/]    Reuse valid final GGUFs only when exact file name + benchmark byte size match (Optional; default false)");
        AnsiConsole.MarkupLine("  [green]--allow-eight-bit-anchor-replacements[/]    Permit final prediction to try replacing 8-bit anchors like Q8_0 (see YAML policy)");
        AnsiConsole.MarkupLine("  [green]--export-external-learned-baselines[/]    Also locally rebuild/export pure learned external baselines such as Unsloth (Optional; default false)");
        AnsiConsole.MarkupLine("  [green]--rebucket-learned-tensor-groups[/]    Compatibility alias; regex rebucketing from DB is enabled by default");
        AnsiConsole.MarkupLine("  [green]--no-rebucket-learned-tensor-groups[/]    Disable safe DB rebucketing and force the slower/full learned-group path instead");
        AnsiConsole.MarkupLine("  [green]--skip-tensor-group-confirm[/]    Skip the native BF16 tensor-group review confirmation prompt for unattended runs (Optional; YAML default true asks)");
        AnsiConsole.MarkupLine("  [green]--selection-max-candidates-per-interior-window[/]    Candidate count retained per interior window (Optional; default = 1)");
        AnsiConsole.MarkupLine("  [green]--config[/]    Path to YAML runtime config. CLI flags override YAML values.");
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine("[bold]Example:[/]");
        AnsiConsole.WriteLine("  mq pipeline --model-dir \"C:\\Models\\Mistral-7B\"");
    }

    private static string ResolveAndValidateOutputDirectory()
    {
        string resolved = OutputPathService.Pipeline(
            Cache.ModelMagicQuantDirectory!, Config.Current.Output.OutputDir);

        Directory.CreateDirectory(resolved);

        string probe = Path.Combine(resolved, $".write_test_{Guid.NewGuid():N}.tmp");
        File.WriteAllText(probe, "ok");
        File.Delete(probe);

        return resolved;
    }

    private static async Task EnsureSqliteReadyAsync(CancellationToken ct = default)
    {
        await using var db = new MagicQuantContext();
        await db.Database.MigrateAsync(ct);
        await CampaignBenchmarkCommits.InitializeAsync(db, ct);

        var model = await db.AiModelHashes
            .FirstOrDefaultAsync(x => x.UniqueHash == Cache.CurrentModelId, ct);

        if (model != null)
            return;

        db.AiModelHashes.Add(new AiModelHash { UniqueHash = Cache.CurrentModelId });
        await db.SaveChangesAsync(ct);
    }
}
