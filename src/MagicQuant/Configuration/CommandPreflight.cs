using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Models;
using MagicQuant.Services;
using MQ.DB.Models;

namespace MagicQuant.Configuration;

/// <summary>Read-only checks before cleanup, dependency setup, model hashing, or database initialization.</summary>
public static class CommandPreflight
{
    public static void Validate(string command, MagicQuantYamlConfig config, IReadOnlyList<CliArg> args)
    {
        string? Get(string name) => args.FirstOrDefault(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase))?.Value;
        if (!new[] { "all", "none", "selected" }.Contains(config.Baselines.StandardBaselinesMode.Trim(), StringComparer.OrdinalIgnoreCase))
            throw new InvalidOperationException("baselines.standard_baselines_mode must be all, selected, or none.");
        if (OperatingSystem.IsLinux() &&
            new[] { "pipeline", "evolution", "build-hybrids", "clone-repository-quants" }.Contains(command, StringComparer.OrdinalIgnoreCase) &&
            !string.IsNullOrWhiteSpace(config.Paths.ModelDir))
        {
            config.Source.TensorInventoryDirectory ??= Path.Combine(Path.GetFullPath(config.Paths.ModelDir),
                "MagicQuant", "TensorInventory");
            config.Source.PreferVerifiedTensorGraph = true;
        }
        if (config.Hardware.BenchmarkFixedOffloadLayers is int fixedLayers &&
            (fixedLayers <= 0 || config.Hardware.BenchmarkGpuIndex is null ||
             config.Hardware.BenchmarkMaxOffloadLayers is int maximum && fixedLayers > maximum))
            throw new InvalidOperationException("hardware.benchmark_fixed_offload_layers requires a positive depth, an explicit GPU index, and compliance with the configured offload ceiling.");
        if (config.Hardware.BenchmarkRocmBlasBackend is string backend &&
            backend is not ("rocblas" or "hipblaslt"))
            throw new InvalidOperationException("hardware.benchmark_rocm_blas_backend must be rocblas or hipblaslt when specified.");
        if (config.Source.PreferVerifiedTensorGraph && string.IsNullOrWhiteSpace(config.Source.TensorInventoryDirectory))
            throw new InvalidOperationException("source.prefer_verified_tensor_graph requires source.tensor_inventory_directory.");
        if (config.Source.SelectedGraphQualificationPath is string graphQualification &&
            (!config.Source.PreferVerifiedTensorGraph || !File.Exists(graphQualification) ||
             config.Hardware.BenchmarkRocmDeviceUuid == null))
            throw new InvalidOperationException("Selected graph qualification requires an existing receipt, tensor graphing and an explicit ROCm device UUID.");
        if (config.Source.SelectedGraphClassQualificationPath is string classQualification &&
            (!File.Exists(classQualification) || config.Hardware.BenchmarkRocmDeviceUuid == null))
            throw new InvalidOperationException("An explicitly configured legacy execution class requires a manifest and an explicit ROCm device UUID.");
        if (Get("ensure-qualified-tensor-config") is not null &&
            (config.Source.SelectedGraphQualificationPath == null ||
             !new[] { "pipeline", "evolution", "build-hybrids" }.Contains(command, StringComparer.OrdinalIgnoreCase)))
            throw new InvalidOperationException("--ensure-qualified-tensor-config requires pipeline and a selected graph qualification file.");
        if (config.Source.FreezeTensorNames?.Any(string.IsNullOrWhiteSpace) == true)
            throw new InvalidOperationException("source.freeze_tensor_names requires non-empty exact GGUF tensor names.");
        if (config.Discovery.ExactSourceComponentTensorNames is { } component &&
            (component.Count == 0 || component.Any(string.IsNullOrWhiteSpace) ||
             component.Distinct(StringComparer.Ordinal).Count() != component.Count ||
             !component.All(name => config.Source.FreezeTensorNames?.Contains(name, StringComparer.Ordinal) == true)))
            throw new InvalidOperationException("discovery.exact_source_component_tensor_names must be a nonempty subset of source.freeze_tensor_names with no duplicates.");
        if (config.Source.ExpectedFrozenTensorTypes is { Count: > 0 } expectedTypes &&
            (string.IsNullOrWhiteSpace(config.Source.GgufPath) ||
             expectedTypes.Any(item => string.IsNullOrWhiteSpace(item.Value) ||
                 !(config.Source.FreezeTensorNames?.Contains(item.Key, StringComparer.Ordinal) ?? false))))
            throw new InvalidOperationException("source.expected_frozen_tensor_types requires a prepared GGUF and matching exact source.freeze_tensor_names.");
        if (config.RequiresVerifiedComponentFootprints &&
            (config.Source.FreezeTensorNames is not { Count: > 0 } || config.QualifiedRehearsal != null))
            throw new InvalidOperationException("Component-excluded size percentages require source.freeze_tensor_names on the ordinary pipeline.");
        if (config.Discovery.MaximumPhysicalQuantizations is int buildLimit &&
            (buildLimit < 0 || !command.Equals("pipeline", StringComparison.OrdinalIgnoreCase) || config.QualifiedRehearsal != null))
            throw new InvalidOperationException("discovery.maximum_physical_quantizations requires a nonnegative limit on the ordinary pipeline.");
        ImatrixService.ValidateExecutionConfiguration(config.Imatrix);
        bool supportsPinnedClone = command.Equals("clone-repository-quants", StringComparison.OrdinalIgnoreCase) &&
            config.Imatrix.RequiredExistingPath != null;
        if (config.Imatrix.RequiredExistingSha256 is string matrixDigest &&
            (matrixDigest.Length != 64 || !matrixDigest.All(Uri.IsHexDigit) || !config.Flags.UseImatrix ||
             config.Flags.ForceImatrixRebuild || config.QualifiedRehearsal != null ||
             (!command.Equals("pipeline", StringComparison.OrdinalIgnoreCase) && !supportsPinnedClone)))
            throw new InvalidOperationException("imatrix.required_existing_sha256 requires enabled, reuse-only calibration on the ordinary pipeline or an explicit imatrix.required_existing_path in clone mode.");
        if (config.Imatrix.RequiredExistingPath is string matrixPath &&
            (config.Imatrix.RequiredExistingSha256 == null || !Path.IsPathFullyQualified(matrixPath) || !File.Exists(matrixPath)))
            throw new InvalidOperationException("imatrix.required_existing_path requires an existing absolute file path and required_existing_sha256.");
        if ((config.Imatrix.RequiredExistingChunkCount.HasValue || config.Imatrix.RequiredExistingChunkSize.HasValue) &&
            (config.Imatrix.RequiredExistingChunkCount is not > 0 ||
             config.Imatrix.RequiredExistingChunkSize is not > 0 ||
             config.Imatrix.RequiredExistingSha256 == null))
            throw new InvalidOperationException("Imatrix coverage requires a positive required_existing_chunk_count and required_existing_chunk_size with required_existing_sha256.");
        if (config.Hardware.BenchmarkRocmDeviceUuid is string uuid &&
            (!OperatingSystem.IsLinux() || config.Hardware.BenchmarkGpuIndex is not >= 0 ||
             uuid.Length != 20 || !uuid.StartsWith("GPU-", StringComparison.Ordinal) || !uuid[4..].All(Uri.IsHexDigit)))
            throw new InvalidOperationException("hardware.benchmark_rocm_device_uuid requires a Linux ROCm GPU UUID and an explicit benchmark_gpu_index.");
        if (config.Hardware.RequireLazyComponentPlacement &&
            (!string.Equals(config.Hardware.BenchmarkLazyMode, "on", StringComparison.OrdinalIgnoreCase) ||
             config.Source.FreezeTensorNames is not { Count: > 0 }))
            throw new InvalidOperationException("hardware.require_lazy_component_placement requires benchmark_lazy_mode: on and exact frozen tensor names.");
        if (config.Discovery.ExcludeExactSourceComponent && config.Hardware.RequireLazyComponentPlacement &&
            (config.Hardware.BenchmarkGpuIndex is not >= 0 || config.Hardware.BenchmarkMaxOffloadLayers is not > 0))
            throw new InvalidOperationException("Component-aware GPU scheduling requires an explicit benchmark GPU and a positive offload cap.");
        PathSafety.ValidateFolderName(config.Paths.ExternalBaselineCacheDirName, "paths.external_baseline_cache_dir_name");
        PathSafety.ValidateFolderName(config.Output.OutputNamePrefix, "output.output_name_prefix");
        var custom = new[] { config.Paths.LlamaRoot, config.Paths.LlamaBin, config.Paths.ConvertScript };
        _ = LlamaRuntimeManifest.NormalizeMode(config.Paths.LlamaRuntime);
        if (custom.Any(p => !string.IsNullOrWhiteSpace(p)))
        {
            if (config.Paths.LlamaRuntime is not null)
                throw new InvalidOperationException("paths.llama_runtime cannot be combined with custom llama.cpp paths.");
            if (custom.Any(string.IsNullOrWhiteSpace))
                throw new InvalidOperationException("Provide all three custom llama.cpp paths: llama_root, llama_bin, convert_script.");
            if (!Directory.Exists(custom[0]) || !Directory.Exists(custom[1]) || !File.Exists(custom[2]))
                throw new InvalidOperationException("One or more custom llama.cpp paths do not exist.");
        }
        if (config.QualifiedRehearsal is { } rehearsal)
        {
            if (!command.Equals("pipeline", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("qualified_rehearsal is only available through pipeline.");
            if (config.Source.GgufPath == null || config.Hardware.BenchmarkGpuIndex == null)
                throw new InvalidOperationException("qualified_rehearsal requires a prepared source GGUF and an explicit benchmark GPU selection.");
            if (rehearsal.MaximumArtifactBytes <= 0 || rehearsal.TokenTarget <= 0)
                throw new InvalidOperationException("qualified_rehearsal requires a positive artifact byte budget and token target.");
            if (rehearsal.ExpectedAppliedImatrixSha256 is string expectedImatrix &&
                (expectedImatrix.Length != 64 || !expectedImatrix.All(Uri.IsHexDigit) ||
                 !config.Flags.UseImatrix || rehearsal.PrepareReferenceOnly))
                throw new InvalidOperationException("expected_applied_imatrix_sha256 requires a SHA-256 and an imatrix-enabled candidate rehearsal.");
            if (rehearsal.MaximumHashReadMibPerSecond is <= 0)
                throw new InvalidOperationException("maximum_hash_read_mib_per_second must be positive.");
            if (rehearsal.UseDirectAuthoritativeHashReads &&
                (!OperatingSystem.IsLinux() || !rehearsal.RetainAuthoritativeDigest ||
                 rehearsal.MaximumHashReadMibPerSecond is not > 0))
                throw new InvalidOperationException("Direct source hashing requires Linux, a retained digest and an explicit positive read limit.");
            if (rehearsal.PrepareAuthoritativeDigestOnly &&
                (!OperatingSystem.IsLinux() || !rehearsal.RetainAuthoritativeDigest || !rehearsal.PrepareReferenceOnly))
                throw new InvalidOperationException("Digest-only preparation requires Linux and retained digest mode on a reference-only profile.");
            int context = rehearsal.FixedContextLength ?? 2048;
            if (rehearsal.FixedContextLength != null && !rehearsal.UseFixedSingleGpuRoute)
                throw new InvalidOperationException("fixed_context_length requires fixed rehearsal routing.");
            if (rehearsal.UseFixedSingleGpuRoute &&
                (config.Hardware.BenchmarkMaxOffloadLayers is not > 0 || context < 4 || rehearsal.TokenTarget < context))
                throw new InvalidOperationException("Fixed rehearsal routing requires a layer cap and a token target covering at least one valid context.");
            if (string.IsNullOrWhiteSpace(rehearsal.ReferenceLogitsDirectory))
                throw new InvalidOperationException("A rehearsal reference directory is required.");
            if (rehearsal.PrepareReferenceOnly && Directory.Exists(rehearsal.ReferenceLogitsDirectory))
                throw new IOException("Reference preparation requires a new output directory.");
            if (rehearsal.PrepareReferenceOnly &&
                (!rehearsal.UseFixedSingleGpuRoute || !rehearsal.UseAuthoritativeSourceComponent))
                throw new InvalidOperationException("Reference preparation requires the authoritative component and fixed single-GPU route.");
            if (config.Flags.ForceRefreshHardwareProbe || config.Flags.ForceImatrixRebuild)
                throw new InvalidOperationException("qualified_rehearsal reuses existing hardware and calibration evidence.");
            if (!File.Exists(rehearsal.CorpusPath))
                throw new FileNotFoundException("The rehearsal corpus is missing.", rehearsal.CorpusPath);
            if (rehearsal.UseAuthoritativeSourceComponent)
            {
                if (config.Source.FreezeTensorNames is not { Count: > 0 } ||
                    !string.IsNullOrWhiteSpace(rehearsal.QualificationPath) ||
                    !string.IsNullOrWhiteSpace(rehearsal.ComponentGgufPath) ||
                    rehearsal.ExternalRecipePath != null || rehearsal.ReuseCompatibleMeasurement || rehearsal.RequireRetainedMeasurement ||
                    rehearsal.MaximumOptimizationBytes is <= 0)
                    throw new InvalidOperationException("Authoritative rehearsal requires exact source tensor names and one fresh built-in candidate without a component donor.");
            }
            else
            {
                foreach (string path in new[] { rehearsal.QualificationPath, rehearsal.ComponentGgufPath })
                    if (!File.Exists(path))
                        throw new FileNotFoundException("A qualified_rehearsal input file is missing.", path);
            }
            if ((rehearsal.ExternalRecipePath == null) != (rehearsal.ExternalRecipeCarrier == null))
                throw new InvalidOperationException("Set both external_recipe_path and external_recipe_carrier for a normalized rehearsal.");
            if ((rehearsal.RestoreGroup != null &&
                 (string.IsNullOrWhiteSpace(rehearsal.RestoreGroup) || rehearsal.RestoreGroups.Count != 0)) ||
                rehearsal.RestoreGroups.Any(string.IsNullOrWhiteSpace) ||
                rehearsal.RestoreGroups.Distinct(StringComparer.OrdinalIgnoreCase).Count() != rehearsal.RestoreGroups.Count ||
                (rehearsal.ExternalRecipePath != null && (rehearsal.RestoreGroup != null || rehearsal.RestoreGroups.Count != 0)))
                throw new InvalidOperationException("Use one restoration field with distinct semantic groups on a built-in candidate.");
            if (rehearsal.ExternalRecipePath is string recipePath)
            {
                if (BaselineQuants.ResolveBuiltInStandardBaseline(rehearsal.ExternalRecipeCarrier!) == null)
                    throw new InvalidOperationException("external_recipe_carrier must name a built-in quantizer carrier.");
                _ = ComponentRecipeNormalization.ReadDiscoveryDonor(File.ReadAllText(recipePath));
            }
            foreach (string name in new[] { "kld_logits_general.bin", "kld_logits_general.evidence.json" })
            {
                string path = Path.Combine(rehearsal.ReferenceLogitsDirectory, name);
                if (rehearsal.PrepareReferenceOnly && File.Exists(path))
                    throw new IOException("Reference preparation needs a fresh output directory.");
                if (!rehearsal.PrepareReferenceOnly && !File.Exists(path))
                    throw new FileNotFoundException("qualified_rehearsal requires general reference logits and their evidence sidecar.", name);
            }
            if (!rehearsal.UseAuthoritativeSourceComponent)
            {
                var qualification = ComponentQualificationManifest.Read(File.ReadAllText(rehearsal.QualificationPath));
                var objective = new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytesExcludingFixedComponent, qualification);
                _ = objective.ResolveSerializedCeiling(rehearsal.MaximumArtifactBytes, rehearsal.MaximumOptimizationBytes);
            }
        }
        if (command.Equals("initialize-llama-cpp", StringComparison.OrdinalIgnoreCase)) return;
        string model = config.Paths.ModelDir ?? "";
        if (string.IsNullOrWhiteSpace(model) || !Directory.Exists(model))
            throw new InvalidOperationException("A valid model directory is required. Set paths.model_dir or --model-dir.");
        model = Path.GetFullPath(model);
        if (config.Source.GgufPath is string preparedSource && !File.Exists(preparedSource))
            throw new FileNotFoundException("Configured source GGUF was not found.", preparedSource);
        string work = Path.Combine(model, "MagicQuant");
        string runtime = string.IsNullOrWhiteSpace(config.Paths.MagicQuantRoot)
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), MagicConstants.MagicQuantFolder)
            : Path.GetFullPath(config.Paths.MagicQuantRoot);
        bool validation = command.Equals("validate-predictions", StringComparison.OrdinalIgnoreCase);
        bool clone = command.Equals("clone-repository-quants", StringComparison.OrdinalIgnoreCase);
        if (!validation)
        {
            if (!Directory.EnumerateFiles(model, "*.safetensors").Any())
                throw new InvalidOperationException("The model directory has no top-level .safetensors files.");
            string modelConfig = Path.Combine(model, "config.json");
            if (!File.Exists(modelConfig)) throw new InvalidOperationException("The source model is missing config.json.");
            using var parsed = JsonDocument.Parse(File.ReadAllText(modelConfig));
            if (parsed.RootElement.ValueKind != JsonValueKind.Object) throw new InvalidOperationException("Model config.json must contain a JSON object.");
            if (string.IsNullOrWhiteSpace(config.Identity.ArchitectureFamilyName))
                throw new InvalidOperationException("Set identity.architecture_family_name or --architecture-family explicitly.");
        }
        string output = validation ? OutputPathService.PredictionValidation(work, Get("output-dir"), config.Output.OutputDir)
            : clone ? OutputPathService.Clone(work, Get("output-dir"), config.Output.OutputDir)
            : OutputPathService.Pipeline(work, config.Output.OutputDir);
        var managed = new List<string>
        {
            Path.Combine(work, "GGUF"), Path.Combine(work, "Benchmarks"), Path.Combine(work, "Logs"), Path.Combine(work, "Runs"),
            Path.Combine(work, config.Paths.ExternalBaselineCacheDirName), Path.Combine(work, ".MagicQuant_tmp"),
            Path.Combine(runtime, MagicConstants.LlamaRepoName), Path.Combine(runtime, LlamaBuilder.RuntimeStorageName), Path.Combine(runtime, MagicConstants.EnvName), Path.Combine(runtime, "Runs")
        };
        if (!string.IsNullOrWhiteSpace(config.Paths.LlamaRoot)) managed.Add(config.Paths.LlamaRoot);
        if (!string.IsNullOrWhiteSpace(config.Paths.LlamaBin)) managed.Add(config.Paths.LlamaBin);
        var disposable = config.Paths.ScratchRoots.Select(path =>
            Path.GetFileName(Path.TrimEndingDirectorySeparator(path)).Equals(".MagicQuant_tmp", StringComparison.OrdinalIgnoreCase)
                ? path : Path.Combine(path, ".MagicQuant_tmp"))
            .Append(Path.Combine(work, ".MagicQuant_tmp")).ToArray();
        managed.AddRange(disposable);
        if (config.Source.TensorInventoryDirectory is { Length: > 0 } inventory)
        {
            if (disposable.Any(root => PathSafety.Contains(root, inventory)))
                throw new InvalidOperationException("The durable tensor inventory cannot live inside disposable scratch.");
            string externalCache = Path.Combine(work, config.Paths.ExternalBaselineCacheDirName);
            if (PathSafety.Contains(externalCache, inventory))
                throw new InvalidOperationException("The durable tensor inventory cannot live inside the disposable external baseline cache.");
            if (PathSafety.Contains(Path.Combine(work, "Benchmarks"), inventory) ||
                PathSafety.Contains(Path.Combine(work, "CloneBenchmarks"), inventory))
                throw new InvalidOperationException("The durable tensor inventory cannot live inside the repairable benchmark directory.");
            managed.Add(inventory);
        }
        if (config.Source.GgufPath is { Length: > 0 } authoritative && PathSafety.Contains(output, PathSafety.ResolveFilePath(authoritative)))
            throw new InvalidOperationException("The export directory cannot contain the authoritative GGUF.");
        PathSafety.ValidateExportDirectory(output, model, runtime, managed.ToArray());
        if (clone)
        {
            string? repo = Get("source-repo") ?? Get("clone-repo");
            string? source = Get("source-json") ?? Get("clone-json");
            if (string.IsNullOrWhiteSpace(repo) == string.IsNullOrWhiteSpace(source))
                throw new InvalidOperationException("Clone requires exactly one of --source-repo or --source-json.");
            if (source != null && !IsHttpUrl(source) && !File.Exists(source))
                throw new InvalidOperationException("The local --source-json manifest does not exist.");
        }
        if (validation && Get("imatrix-path") is { } matrix && !File.Exists(matrix))
            throw new InvalidOperationException("The validation --imatrix-path does not exist.");
        if (config.Flags.UseImatrix && config.Imatrix.DatasetLocalFile is { Length: > 0 } dataset && !File.Exists(dataset))
            throw new InvalidOperationException("imatrix.dataset_local_file does not exist.");
    }

    private static bool IsHttpUrl(string source) => Uri.TryCreate(source, UriKind.Absolute, out var uri) && uri.Scheme is "http" or "https";
}
