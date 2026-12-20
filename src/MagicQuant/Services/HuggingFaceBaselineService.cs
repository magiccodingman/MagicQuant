using Microsoft.EntityFrameworkCore;
using MQ.DB.Data;
using System.Text.Json;
using System.Text.RegularExpressions;
using MagicQuant.Runtime;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MQ.DB;
using MQ.DB.Models;
using MQ.DB.Models.DbModels;
using Spectre.Console;

namespace MagicQuant.Services;

public sealed class HuggingFaceBaselineService
{
    private readonly PythonManager _python;

    public HuggingFaceBaselineService(PythonManager python)
    {
        _python = python ?? throw new ArgumentNullException(nameof(python));
    }


    public async Task<IReadOnlyList<ResolvedCustomBaselineSpec>> PrecheckAndRegisterConfiguredBaselinesAsync(CancellationToken ct = default, string? authoritativePath = null)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        await EnsureHubSupportAsync();

        int architectureFamilyId = Cache.CurrentArchitectureFamilyId
            ?? throw new InvalidOperationException("Custom baseline sync requires the architecture family to be resolved first.");

        var enabledRepos = Config.Current.Baselines.CustomRepositories.Where(x => x.Enabled).ToList();
        bool canPlanCompetitive = false;
        if (enabledRepos.Count != 0 && Config.FreezeFormats.Length != 0 &&
            !Config.Current.Source.StrictExternalFreezeFormats && authoritativePath != null)
        {
            var source = await new GgufMetadataReader(_python).ReadAsync(authoritativePath, Cache.OutputDirectory!, ct,
                freezeFormats: Config.FreezeFormats, freezeTensorNames: Config.FreezeTensorNames,
                fingerprintProtectedPayloads: false, readProtectedOptions: true);
            var strict = Config.FreezeTensorNames.ToHashSet(StringComparer.Ordinal);
            canPlanCompetitive = source.ProtectedTensors.Keys.Any(name => source.EncodingLayouts.Keys.Any(format =>
                SourceRelativeRecipePolicy.CanReleaseFormatFreeze(source, name, format, strict)));
        }
        var resolved = new List<ResolvedCustomBaselineSpec>();
        BaselineQuants.ResetDynamicCustomBaselines();

        AnsiConsole.Write(new Rule("[yellow]Custom Baseline DB Sync[/]") { Justification = Justify.Left });
        AnsiConsole.MarkupLine($"[grey]Enabled custom repositories:[/] [cyan]{enabledRepos.Count:N0}[/]");

        await using var db = new MagicQuantContext();
        var existingDefinitions = await db.BaselineQuantDefinitions
            .Where(x => x.ArchitectureFamilyId == architectureFamilyId && x.IsCustomBaseline)
            .ToListAsync(ct);

        foreach (var definition in existingDefinitions)
        {
            definition.IsActiveInCurrentConfig = false;
            definition.LastUpdatedUtc = DateTime.UtcNow;
        }

        RegisterHistoricalDefinitions(existingDefinitions);

        var existingDynamicIdsByCanonicalKey = existingDefinitions
            .Where(x => !string.IsNullOrWhiteSpace(x.NormalizedCanonicalKey))
            .GroupBy(x => x.NormalizedCanonicalKey, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.OrderBy(x => x.RuntimeBaselineId).First().RuntimeBaselineId, StringComparer.Ordinal);

        var reservedIds = BaselineQuants.GetAllRecognizedBaselines().Select(x => x.UniqueId).ToHashSet();
        foreach (var persistedId in existingDefinitions.Select(x => x.RuntimeBaselineId))
            reservedIds.Add(persistedId);

        // An entirely allocated catalog can still resume using its existing IDs.
        byte nextId = BaselineQuants.FirstDynamicCustomBaselineId;
        var now = DateTime.UtcNow;

        foreach (var repo in enabledRepos)
        {
            if (string.IsNullOrWhiteSpace(repo.RepoId))
                throw new InvalidOperationException("Custom baseline repository entry is missing repo_id.");

            if (repo.Includes.Count == 0)
                throw new InvalidOperationException($"Custom baseline repository '{repo.RepoId}' is enabled but has zero include entries.");

            string revisionLabel = string.IsNullOrWhiteSpace(repo.Revision)
                ? "main"
                : repo.Revision!;
            AnsiConsole.MarkupLine(
                $"[cyan]Repo:[/] {Markup.Escape(repo.RepoId)} [grey](revision={Markup.Escape(revisionLabel)}, includes={repo.Includes.Count})[/]");

            var repoFiles = repo.Revision is { Length: 40 } pin && pin.All(Uri.IsHexDigit)
                ? await DerivedEvidenceCache.GetAsync("provider-list-v1", new { repo.RepoId, pin },
                    () => ListRepoFilesAsync(repo.RepoId, pin, ct), ct)
                : await ListRepoFilesAsync(repo.RepoId, repo.Revision, ct);
            if (repoFiles.Count == 0)
                throw new InvalidOperationException($"No files were returned from Hugging Face repo '{repo.RepoId}'.");

            var ggufRepoFiles = repoFiles.Where(x => x.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)).ToList();
            AnsiConsole.MarkupLine($"  [grey]GGUF files discovered:[/] [cyan]{ggufRepoFiles.Count:N0}[/]");

            string shortSourceName = string.IsNullOrWhiteSpace(repo.ShortSourceName)
                ? DeriveShortSourceName(repo.RepoId)
                : repo.ShortSourceName!.Trim();

            foreach (var include in repo.Includes)
            {
                if (string.IsNullOrWhiteSpace(include.BaselineFamily))
                    throw new InvalidOperationException($"Repo '{repo.RepoId}' has an include entry missing baseline_family.");

                var standardFamily = BaselineQuants.ResolveBuiltInStandardBaseline(include.BaselineFamily)
                    ?? throw new InvalidOperationException(
                        $"Custom baseline include '{include.BaselineFamily}' in repo '{repo.RepoId}' could not be matched to a built-in baseline family.");

                string resolvedFileName = ResolveRepoFileName(repoFiles, include, standardFamily);
                var splitFiles = ResolveSplitFileNames(resolvedFileName, repo.Revision, include.ShardFiles);
                if (include.ShardFiles.Count > 0 && (!OperatingSystem.IsLinux() ||
                    !Config.Current.Baselines.PreferPinnedDirectory))
                    throw new InvalidOperationException("Explicit shard paths require pinned directory recipe learning on Linux.");
                foreach (string shard in splitFiles)
                {
                    if (!repoFiles.Contains(shard, StringComparer.Ordinal))
                        throw new InvalidOperationException($"Configured split baseline '{resolvedFileName}' is missing shard '{shard}'.");
                }
                foreach (bool competitive in canPlanCompetitive ? new[] { false, true } : [false])
                {
                    string variant = competitive
                        ? QuantizationService.CompetitiveExternalRecipeSuffix : "|preserved-source-relative-v1";
                    string normalizedRepo = BaselineDefinitionResolver.NormalizeRepoId(repo.RepoId);
                    string normalizedFile = BaselineDefinitionResolver.NormalizeFileName(resolvedFileName) + variant;
                    string canonicalKey = BuildCanonicalKey(Cache.CurrentArchitectureFamilyName, repo.RepoId, resolvedFileName) + variant;
                    string normalizedCanonicalKey = BaselineDefinitionResolver.NormalizeCanonicalKey(canonicalKey);

                    string displayName = string.IsNullOrWhiteSpace(include.DisplayName)
                        ? $"{shortSourceName}-{standardFamily.Names[0]}"
                        : include.DisplayName!.Trim();

                    if (canPlanCompetitive)
                        displayName += competitive ? "-competitive" : "-preserved";

                    bool requiresImatrix = include.RequiresImatrix ?? standardFamily.RequiresImatrix;
                    bool allowAsLearning = include.AllowAsLearningBaseline ?? repo.AllowAsLearningBaseline;
                    bool allowAsCarrier = include.AllowAsCombinationCarrier ?? repo.AllowAsCombinationCarrier;
                    bool allowAsExplicit = include.AllowAsExplicitGroupCandidate ?? repo.AllowAsExplicitGroupCandidate;
                    string quantizeBaseName = string.IsNullOrWhiteSpace(include.QuantizeBaseName)
                        ? standardFamily.Names[0]
                        : include.QuantizeBaseName!.Trim();

                    var bannedGroups = include.BannedGroupIds.Count > 0
                        ? include.BannedGroupIds.ToArray()
                        : standardFamily.BannedGroupIds.ToArray();

                    var definition = existingDefinitions.FirstOrDefault(x =>
                        string.Equals(x.NormalizedSourceRepository, normalizedRepo, StringComparison.Ordinal) &&
                        string.Equals(x.NormalizedSourceFileName, normalizedFile, StringComparison.Ordinal));

                    if (definition != null && !string.Equals(definition.BaselineFamily, standardFamily.Names[0], StringComparison.Ordinal) && !include.ForceRelearn)
                    {
                        throw new InvalidOperationException(
                            $"Custom baseline semantic family changed for {repo.RepoId}/{resolvedFileName}: " +
                            $"DB has '{definition.BaselineFamily}', YAML now says '{standardFamily.Names[0]}'. " +
                            "This is destructive. Set this include's force_relearn: true so MagicQuant can plan and confirm targeted invalidation before resyncing the definition.");
                    }

                    byte dynamicBaselineId = definition?.RuntimeBaselineId ?? ResolveDynamicBaselineId(
                        normalizedCanonicalKey,
                        existingDynamicIdsByCanonicalKey,
                        reservedIds,
                        ref nextId);

                    var nextDefinition = new BaselineQuantDefinition
                    {
                        ArchitectureFamilyId = architectureFamilyId,
                        RuntimeBaselineId = dynamicBaselineId,
                        CanonicalKey = canonicalKey,
                        NormalizedCanonicalKey = normalizedCanonicalKey,
                        BaselineName = displayName,
                        DisplayName = displayName,
                        QuantizeBaseArgumentName = quantizeBaseName,
                        DefaultTensorSchemeId = standardFamily.PrimaryTensorWeightScheme.UniqueId,
                        DefaultTensorSchemeName = standardFamily.PrimaryTensorWeightScheme.Names[0],
                        SourceKind = repo.SourceKind,
                        SourceOwner = DeriveSourceOwner(repo.RepoId),
                        SourceRepository = repo.RepoId,
                        NormalizedSourceRepository = normalizedRepo,
                        SourceFileName = resolvedFileName,
                        NormalizedSourceFileName = normalizedFile,
                        ShortSourceName = shortSourceName,
                        BaselineFamily = standardFamily.Names[0],
                        IsCustomBaseline = true,
                        IsLearningBaseline = allowAsLearning,
                        IsCombinationCarrierCandidate = allowAsCarrier,
                        IsExplicitGroupCombinationCandidate = allowAsExplicit,
                        RequiresImatrix = requiresImatrix,
                        BitRange = standardFamily.BitRange,
                        ExplicitCandidateSortOrder = standardFamily.ExplicitCandidateSortOrder,
                        IsActiveInCurrentConfig = true,
                        FirstSeenUtc = definition?.FirstSeenUtc ?? now,
                        LastSeenUtc = now,
                        LastUpdatedUtc = now
                    };

                    if (definition == null)
                    {
                        definition = nextDefinition;
                        db.BaselineQuantDefinitions.Add(definition);
                        existingDefinitions.Add(definition);
                    }
                    else
                    {
                        MagicQuantContext.ApplyBaselineDefinitionUpdate(definition, nextDefinition, preserveFirstSeen: true);
                    }

                    var dynamicBaseline = BaselineQuants.CreateDynamicCustomBaseline(
                        uniqueId: dynamicBaselineId,
                        displayName: displayName,
                        quantizeBaseArgumentName: quantizeBaseName,
                        sourceRepository: repo.RepoId,
                        sourceFileName: resolvedFileName,
                        shortSourceName: shortSourceName,
                        sourceOwner: DeriveSourceOwner(repo.RepoId),
                        sourceKind: repo.SourceKind,
                        canonicalKey: canonicalKey,
                        primaryTensorWeightScheme: standardFamily.PrimaryTensorWeightScheme,
                        learnedMatchTensorWeightSchemes: standardFamily.LearnedMatchTensorWeightSchemes,
                        bannedGroupIds: bannedGroups,
                        requiresImatrix: requiresImatrix,
                        isLearningBaseline: allowAsLearning,
                        isCombinationCarrierCandidate: allowAsCarrier,
                        isExplicitGroupCombinationCandidate: allowAsExplicit,
                        bitRange: standardFamily.BitRange,
                        explicitCandidateSortOrder: standardFamily.ExplicitCandidateSortOrder);

                    BaselineQuants.RegisterDynamicCustomBaseline(dynamicBaseline);

                    var spec = new ResolvedCustomBaselineSpec
                    {
                        DynamicBaselineId = dynamicBaseline.UniqueId,
                        BaselineQuantDefinitionId = definition.Id == 0 ? null : definition.Id,
                        CanonicalKey = dynamicBaseline.CanonicalKey,
                        DisplayName = dynamicBaseline.Names[0],
                        RepoId = repo.RepoId,
                        Revision = repo.Revision,
                        SourceOwner = dynamicBaseline.SourceOwner ?? string.Empty,
                        SourceFileName = dynamicBaseline.SourceFileName ?? string.Empty,
                        ShardFiles = include.ShardFiles.ToArray(),
                        ShortSourceName = dynamicBaseline.ShortSourceName ?? shortSourceName,
                        BaselineFamily = standardFamily.Names[0],
                        QuantizeBaseName = dynamicBaseline.QuantizeBaseArgumentName,
                        RequiresImatrix = dynamicBaseline.RequiresImatrix,
                        AllowAsLearningBaseline = dynamicBaseline.IsLearningBaseline,
                        AllowAsCombinationCarrier = dynamicBaseline.IsCombinationCarrierCandidate,
                        AllowAsExplicitGroupCandidate = dynamicBaseline.IsExplicitGroupCombinationCandidate,
                        ForceRelearn = include.ForceRelearn,
                        IsActiveInCurrentConfig = true,
                        BannedGroupIds = dynamicBaseline.BannedGroupIds
                    };

                    resolved.Add(spec);
                    AnsiConsole.MarkupLine(
                        $"  [green]Resolved:[/] id=[cyan]{dynamicBaseline.UniqueId}[/] family=[yellow]{Markup.Escape(standardFamily.Names[0])}[/] file=[blue]{Markup.Escape(resolvedFileName)}[/] learning={allowAsLearning} carrier={allowAsCarrier} explicit={allowAsExplicit} relearn={include.ForceRelearn}");
                }
            }
        }

        await db.SaveChangesAsync(ct);

        foreach (var spec in resolved.Where(x => x.BaselineQuantDefinitionId == null))
        {
            var definition = await db.BaselineQuantDefinitions.AsNoTracking().FirstAsync(x =>
                x.ArchitectureFamilyId == architectureFamilyId &&
                x.RuntimeBaselineId == spec.DynamicBaselineId, ct);
            spec.BaselineQuantDefinitionId = definition.Id;
        }

        RegisterHistoricalDefinitions(existingDefinitions.Where(x => !x.IsActiveInCurrentConfig));

        Config.SetResolvedCustomBaselines(resolved);
        BaselineQuants.ValidateIntegrityOrThrow();

        AnsiConsole.MarkupLine($"[green]Custom baseline sync complete:[/] [cyan]{resolved.Count:N0}[/] active custom baseline(s); [cyan]{existingDefinitions.Count(x => !x.IsActiveInCurrentConfig):N0}[/] inactive historical definition(s) retained.");
        return resolved;
    }

    private static void RegisterHistoricalDefinitions(IEnumerable<BaselineQuantDefinition> definitions)
    {
        foreach (var definition in definitions.Where(x => x.IsCustomBaseline))
        {
            try
            {
                var runtime = BaselineDefinitionResolver.ToRuntimeBaseline(definition, forceInactiveRegistration: true);
                BaselineQuants.RegisterDynamicCustomBaseline(runtime);
            }
            catch
            {
                // A bad historical row should not prevent active YAML from being resolved.
                // It simply will not be available for runtime TensorConfig hydration until fixed.
            }
        }
    }

    private static byte ResolveDynamicBaselineId(
        string normalizedCanonicalKey,
        IReadOnlyDictionary<string, byte> existingDynamicIdsByCanonicalKey,
        HashSet<byte> reservedIds,
        ref byte nextId)
    {
        if (!string.IsNullOrWhiteSpace(normalizedCanonicalKey) &&
            existingDynamicIdsByCanonicalKey.TryGetValue(normalizedCanonicalKey, out var existingId))
        {
            reservedIds.Add(existingId);
            return existingId;
        }

        while (reservedIds.Contains(nextId))
        {
            if (nextId >= 199)
                throw new InvalidOperationException("No free dynamic baseline ids remain in the configured range.");

            nextId++;
        }

        var allocated = nextId;
        reservedIds.Add(allocated);

        if (nextId < 199)
            nextId++;

        return allocated;
    }

    internal async Task<PinnedGgufDonor?> TryReadPinnedDirectoryAsync(
        BaselineQuants baseline, string workingDirectory, CancellationToken ct)
    {
        if (!Config.Current.Baselines.PreferPinnedDirectory || !OperatingSystem.IsLinux())
            return null;
        var spec = Config.GetResolvedCustomBaseline(baseline.CanonicalKey);
        if (spec?.Revision is not { Length: 40 } revision || !revision.All(Uri.IsHexDigit))
            return null;
        try
        {
            using var metadata = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false });
            using var ranges = new HttpClient(new HttpClientHandler { AllowAutoRedirect = true });
            var remote = new HuggingFacePinnedRangeReader(metadata, ranges);
            var files = ResolveSplitFileNames(spec.SourceFileName, revision, spec.ShardFiles);
            if (files.Count == 0)
                files = [spec.SourceFileName];
            var reader = new HuggingFaceGgufDirectoryReader(remote, new GgufMetadataReader(_python));
            var directories = new List<PinnedGgufDirectory>(files.Count);
            foreach (string file in files)
            {
                bool fetched = false;
                var directory = await DerivedEvidenceCache.GetAsync("provider-directory-v1",
                    new { spec.RepoId, revision, file }, async () =>
                    {
                        var pinned = await remote.ResolveProviderObjectAsync(spec.RepoId, revision, file, ct);
                        fetched = true;
                        return await reader.ReadAsync(pinned, workingDirectory, ct);
                    }, ct);
                directories.Add(fetched ? directory : directory with { BytesFetched = 0 });
            }
            return PinnedGgufDonor.Combine(directories);
        }
        catch (Exception ex) when (!ct.IsCancellationRequested &&
            ex is HttpRequestException or IOException or InvalidDataException or InvalidOperationException or ArgumentException or TaskCanceledException)
        {
            if (spec.ShardFiles.Count > 0)
                throw new InvalidOperationException($"Pinned directory could not verify the explicitly listed shards of '{spec.SourceFileName}' ({ex.GetType().Name}).");
            // Do not print HTTP exception messages which may include signed object URLs.
            AnsiConsole.WriteLine($"Pinned directory unavailable ({ex.GetType().Name}). Using the conventional external download.");
            return null;
        }
    }

    public async Task<string> DownloadBaselineAsync(BaselineQuants baseline, string destinationPath, bool forceRedownload = false, CancellationToken ct = default)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("provider.full-download");
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        if (!baseline.IsExternalRepositoryBaseline)
            throw new InvalidOperationException($"Baseline '{baseline.Names[0]}' is not an external repository baseline.");

        await EnsureHubSupportAsync();

        var spec = Config.GetResolvedCustomBaseline(baseline.CanonicalKey)
            ?? throw new InvalidOperationException($"No resolved custom baseline spec exists for canonical key '{baseline.CanonicalKey}'.");

        if (spec.ShardFiles.Count > 0)
            throw new InvalidOperationException($"'{spec.SourceFileName}' uses explicit shard paths and must be learned from verified pinned directories.");
        var splitFiles = ResolveSplitFileNames(spec.SourceFileName, spec.Revision);
        bool split = splitFiles.Count > 0;

        Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);

        string payloadPath = Path.Combine(Path.GetDirectoryName(destinationPath)!, $"hf_download_{Guid.NewGuid():N}.json");
        string scriptPath = Path.Combine(Path.GetDirectoryName(destinationPath)!, $"hf_download_{Guid.NewGuid():N}.py");
        string resultPath = Path.Combine(Path.GetDirectoryName(destinationPath)!, $"hf_download_result_{Guid.NewGuid():N}.json");
        string atomicStagingPath = destinationPath + $".partial.{Guid.NewGuid():N}";

        try
        {
            await File.WriteAllTextAsync(payloadPath, JsonSerializer.Serialize(new
            {
                repo_id = spec.RepoId,
                revision = spec.Revision,
                file_name = spec.SourceFileName,
                split_files = splitFiles,
                target_path = destinationPath,
                force_redownload = forceRedownload,
                result_path = resultPath
            }), ct);

            const string py = """
            import json
            import os
            import sys
            from huggingface_hub import hf_hub_download

            payload_path = sys.argv[1]
            with open(payload_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)

            target_path = payload['target_path']
            result_path = payload['result_path']
            os.makedirs(os.path.dirname(target_path), exist_ok=True)

            try:
                names = payload['split_files'] or [payload['file_name']]
                paths = [
                    hf_hub_download(
                        repo_id=payload['repo_id'],
                        revision=payload.get('revision') or None,
                        filename=name,
                        local_dir=os.path.dirname(target_path),
                        force_download=payload.get('force_redownload', False),
                    )
                    for name in names
                ]
                result = {'ok': True, 'downloaded_paths': paths}
            except Exception as ex:
                result = {
                    'ok': False,
                    'error': str(ex),
                }

            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result, f)
            """;

            await File.WriteAllTextAsync(scriptPath, py, ct);
            await _python.RunPythonScriptAsync(scriptPath, [payloadPath], ct: ct);

            var json = JsonDocument.Parse(await File.ReadAllTextAsync(resultPath, ct)).RootElement;
            if (!json.GetProperty("ok").GetBoolean())
                throw new InvalidOperationException($"External baseline download failed: {json.GetProperty("error").GetString()}");

            string destinationDirectory = Path.GetDirectoryName(Path.GetFullPath(destinationPath))!;
            var downloadedPaths = json.GetProperty("downloaded_paths").EnumerateArray()
                .Select(path => path.GetString() ?? throw new InvalidOperationException("External baseline download returned a null path."))
                .ToArray();
            if (downloadedPaths.Length != (split ? splitFiles.Count : 1))
                throw new InvalidOperationException("External baseline download returned an incomplete file list.");

            foreach (string path in downloadedPaths)
            {
                if (!IsPathInsideDirectory(path, destinationDirectory))
                    throw new InvalidOperationException($"External baseline download escaped its staging directory: {path}");
                if (!File.Exists(path) || !HasGgufMagic(path))
                    throw new InvalidOperationException($"Downloaded external baseline is not a valid GGUF file: {path}");
            }

            string downloadedPath = downloadedPaths[0];
            bool reused = !split && CanReuseDownloadedFile(downloadedPath, destinationPath);
            if (split)
            {
                string llamaBin = Cache.LlamaBin ?? throw new InvalidOperationException("llama.cpp binaries are not configured.");
                string executable = Path.Combine(llamaBin, OperatingSystem.IsWindows() ? "llama-gguf-split.exe" : "llama-gguf-split");
                if (!File.Exists(executable))
                    throw new FileNotFoundException("Split external baselines require llama-gguf-split in llama_bin.", executable);

                var command = new NativeCommand(executable, ["--merge", downloadedPath, atomicStagingPath]);
                var result = await new ProcessRunner().RunAsync(command.CreateStartInfo(), ct: ct);
                if (result.ExitCode != 0 || !File.Exists(atomicStagingPath) || !HasGgufMagic(atomicStagingPath))
                    throw new InvalidOperationException($"External baseline split merge failed: {result.StdErr}");
                File.Move(atomicStagingPath, destinationPath, overwrite: true);
            }
            else if (!reused && !PathsReferToSameLocation(downloadedPath, destinationPath))
            {
                await CopyDownloadedFileAtomicallyAsync(downloadedPath, atomicStagingPath, destinationPath, ct);
            }

            if (!File.Exists(destinationPath) || new FileInfo(destinationPath).Length == 0 || !HasGgufMagic(destinationPath))
                throw new InvalidOperationException($"External baseline staging produced no valid GGUF file: {destinationPath}");

            foreach (string path in downloadedPaths)
            {
                if (!PathsReferToSameLocation(path, destinationPath))
                    await HardDeleteHelper.DeleteFileIfExistsAsync(path);
            }

            AnsiConsole.MarkupLine(reused
                ? $"[grey]Reusing verified cached external baseline:[/] {Markup.Escape(destinationPath)}"
                : $"[green]Downloaded and atomically staged external baseline:[/] {Markup.Escape(destinationPath)}");
            return destinationPath;
        }
        finally
        {
            TryDelete(payloadPath);
            TryDelete(scriptPath);
            TryDelete(resultPath);
            TryDelete(atomicStagingPath);
        }
    }

    internal static IReadOnlyList<string> ResolveSplitFileNames(string fileName, string? revision, IReadOnlyList<string>? configuredShards = null)
    {
        var shard = Regex.Match(fileName, @"^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        if (!shard.Success)
        {
            if (configuredShards is { Count: > 0 })
                throw new InvalidOperationException("Explicit shard paths require an indexed primary GGUF.");
            return [];
        }

        string countText = shard.Groups[3].Value;
        int count = int.Parse(countText, System.Globalization.CultureInfo.InvariantCulture);
        if (shard.Groups[2].Value != "00001" || count < 2)
            throw new InvalidOperationException("A split baseline include must specify the first GGUF shard.");
        if (revision == null || !Regex.IsMatch(revision, @"\A[0-9a-fA-F]{40}\z"))
            throw new InvalidOperationException("A split baseline requires a full Hugging Face commit SHA.");

        if (configuredShards is { Count: > 0 })
        {
            if (configuredShards.Count != count ||
                !string.Equals(configuredShards[0], fileName, StringComparison.Ordinal) ||
                configuredShards.Distinct(StringComparer.Ordinal).Count() != count ||
                configuredShards.Any(path => !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ||
                    path.Contains('\\') || path.Split('/').Any(segment => segment is "" or "." or "..")))
                throw new InvalidOperationException("Explicit shard paths must match the declared count, start with the primary GGUF and contain unique repository-relative GGUF files.");
            return configuredShards.ToArray();
        }

        return Enumerable.Range(1, count)
            .Select(number => FormattableString.Invariant($"{shard.Groups[1].Value}-{number:00000}-of-{countText}.gguf"))
            .ToArray();
    }

    internal static bool CanReuseDownloadedFile(string downloadedPath, string destinationPath)
    {
        if (!File.Exists(downloadedPath) || !File.Exists(destinationPath) ||
            !HasGgufMagic(downloadedPath) || !HasGgufMagic(destinationPath))
        {
            return false;
        }

        var downloaded = new FileInfo(downloadedPath);
        var destination = new FileInfo(destinationPath);
        return downloaded.Length > 0 &&
               downloaded.Length == destination.Length &&
               downloaded.LastWriteTimeUtc == destination.LastWriteTimeUtc;
    }

    internal static bool IsPathInsideDirectory(string childPath, string parentDirectory)
    {
        string child = ResolvePhysicalPath(childPath)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string parent = ResolvePhysicalPath(parentDirectory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);

        return child.StartsWith(parent + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
    }

    internal static bool PathsReferToSameLocation(string firstPath, string secondPath)
    {
        return string.Equals(
            ResolvePhysicalPath(firstPath).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            ResolvePhysicalPath(secondPath).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
            StringComparison.OrdinalIgnoreCase);
    }

    private static string ResolvePhysicalPath(string path)
    {
        string fullPath = Path.GetFullPath(path);
        string root = Path.GetPathRoot(fullPath)
            ?? throw new InvalidOperationException($"Path '{path}' has no filesystem root.");
        string current = root;
        string relative = Path.GetRelativePath(root, fullPath);

        foreach (string component in relative.Split(
                     [Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar],
                     StringSplitOptions.RemoveEmptyEntries))
        {
            current = Path.Combine(current, component);

            FileSystemInfo info = Directory.Exists(current)
                ? new DirectoryInfo(current)
                : new FileInfo(current);

            if (!info.Exists || string.IsNullOrWhiteSpace(info.LinkTarget))
                continue;

            current = info.ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? current;
        }

        return Path.GetFullPath(current);
    }

    private static bool HasGgufMagic(string path)
    {
        try
        {
            Span<byte> magic = stackalloc byte[4];
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            return stream.Read(magic) == magic.Length && magic.SequenceEqual("GGUF"u8);
        }
        catch
        {
            return false;
        }
    }

    private static async Task CopyDownloadedFileAtomicallyAsync(
        string sourcePath,
        string stagingPath,
        string destinationPath,
        CancellationToken ct)
    {
        try
        {
            await using (var source = new FileStream(
                             sourcePath, FileMode.Open, FileAccess.Read, FileShare.Read,
                             bufferSize: 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
            await using (var staging = new FileStream(
                             stagingPath, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                             bufferSize: 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
            {
                await source.CopyToAsync(staging, 1024 * 1024, ct);
                await staging.FlushAsync(ct);
            }

            File.SetLastWriteTimeUtc(stagingPath, File.GetLastWriteTimeUtc(sourcePath));
            File.Move(stagingPath, destinationPath, overwrite: true);
        }
        catch
        {
            TryDelete(stagingPath);
            throw;
        }
    }


    public async Task<string> DownloadRepositoryFileAsync(
        string repoId,
        string fileName,
        string destinationPath,
        bool forceRedownload = true,
        CancellationToken ct = default)
    {
        using var runCancellation = CancellationTokenSource.CreateLinkedTokenSource(ct, MagicQuant.Runtime.RunCancellation.Token);
        ct = runCancellation.Token;
        ct.ThrowIfCancellationRequested();
        await EnsureHubSupportAsync();

        if (string.IsNullOrWhiteSpace(repoId))
            throw new ArgumentException("Hugging Face repo id is required.", nameof(repoId));
        if (string.IsNullOrWhiteSpace(fileName))
            throw new ArgumentException("Hugging Face file name is required.", nameof(fileName));
        if (string.IsNullOrWhiteSpace(destinationPath))
            throw new ArgumentException("Destination path is required.", nameof(destinationPath));

        Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);

        string tempDir = Cache.ExternalBaselineCacheDirectory ?? Cache.MagicQuantDirectory ?? AppContext.BaseDirectory;
        Directory.CreateDirectory(tempDir);

        string payloadPath = Path.Combine(tempDir, $"hf_download_file_{Guid.NewGuid():N}.json");
        string resultPath = Path.Combine(tempDir, $"hf_download_file_result_{Guid.NewGuid():N}.json");
        string scriptPath = Path.Combine(tempDir, $"hf_download_file_{Guid.NewGuid():N}.py");

        try
        {
            await File.WriteAllTextAsync(payloadPath, JsonSerializer.Serialize(new
            {
                repo_id = repoId,
                file_name = fileName,
                destination_path = destinationPath,
                force_redownload = forceRedownload
            }), ct);

            const string py = """
            import json
            import os
            import shutil
            import sys
            from huggingface_hub import hf_hub_download

            payload_path = sys.argv[1]
            with open(payload_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)

            target_path = payload['destination_path']
            result_path = target_path + '.download_result.json'
            os.makedirs(os.path.dirname(target_path), exist_ok=True)

            try:
                downloaded = hf_hub_download(
                    repo_id=payload['repo_id'],
                    filename=payload['file_name'],
                    local_dir=os.path.dirname(target_path),
                    force_download=payload.get('force_redownload', True),
                )

                if os.path.abspath(downloaded) != os.path.abspath(target_path):
                    if os.path.exists(target_path):
                        os.remove(target_path)
                    shutil.copy2(downloaded, target_path)

                result = {'ok': True, 'downloaded_path': target_path, 'size_bytes': os.path.getsize(target_path)}
            except Exception as ex:
                result = {'ok': False, 'error': str(ex)}

            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result, f)
            """;

            await File.WriteAllTextAsync(scriptPath, py, ct);
            await _python.RunPythonScriptAsync(scriptPath, $"\"{payloadPath}\"");

            string pythonResultPath = destinationPath + ".download_result.json";
            File.Move(pythonResultPath, resultPath, overwrite: true);

            var json = JsonDocument.Parse(await File.ReadAllTextAsync(resultPath, ct)).RootElement;
            if (!json.GetProperty("ok").GetBoolean())
                throw new InvalidOperationException($"Hugging Face file download failed: {json.GetProperty("error").GetString()}");

            if (!File.Exists(destinationPath) || new FileInfo(destinationPath).Length == 0)
                throw new InvalidOperationException($"Hugging Face file download completed but produced no file: {destinationPath}");

            AnsiConsole.MarkupLine($"[green]Downloaded repository file:[/] {Markup.Escape(repoId)}/{Markup.Escape(fileName)} -> {Markup.Escape(destinationPath)}");
            return destinationPath;
        }
        finally
        {
            TryDelete(payloadPath);
            TryDelete(scriptPath);
            TryDelete(resultPath);
            TryDelete(destinationPath + ".download_result.json");
        }
    }

    private async Task EnsureHubSupportAsync()
    {
        string? version = await _python.GetInstalledVersionAsync("huggingface_hub");
        if (version != null)
            return;

        AnsiConsole.MarkupLine("[cyan]Installing huggingface_hub (includes Hub download/CLI support)...[/]");
        await _python.RunPipInstallAsync("--upgrade huggingface_hub");
    }

    private async Task<List<string>> ListRepoFilesAsync(
        string repoId,
        string? revision,
        CancellationToken ct)
    {
        string tempDir = Cache.ExternalBaselineCacheDirectory ?? Cache.MagicQuantDirectory ?? AppContext.BaseDirectory;
        Directory.CreateDirectory(tempDir);

        string payloadPath = Path.Combine(tempDir, $"hf_repo_list_{Guid.NewGuid():N}.json");
        string resultPath = Path.Combine(tempDir, $"hf_repo_list_result_{Guid.NewGuid():N}.json");
        string scriptPath = Path.Combine(tempDir, $"hf_repo_list_{Guid.NewGuid():N}.py");

        try
        {
            await File.WriteAllTextAsync(payloadPath, JsonSerializer.Serialize(new
            {
                repo_id = repoId,
                revision,
                result_path = resultPath
            }), ct);

            const string py = """
            import json
            import sys
            from huggingface_hub import HfApi

            payload_path = sys.argv[1]
            with open(payload_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)

            result_path = payload['result_path']
            try:
                files = HfApi().list_repo_files(
                    repo_id=payload['repo_id'],
                    revision=payload.get('revision') or None,
                )
                result = {'success': True, 'files': files}
            except Exception as ex:
                result = {'success': False, 'error': str(ex), 'files': []}

            with open(result_path, 'w', encoding='utf-8') as f:
                json.dump(result, f)
            """;

            await File.WriteAllTextAsync(scriptPath, py, ct);
            await _python.RunPythonScriptAsync(scriptPath, $"\"{payloadPath}\"");

            using var doc = JsonDocument.Parse(await File.ReadAllTextAsync(resultPath, ct));
            if (!doc.RootElement.TryGetProperty("success", out var successProp) || !successProp.GetBoolean())
            {
                string error = doc.RootElement.TryGetProperty("error", out var errProp) ? errProp.GetString() ?? "unknown error" : "unknown error";
                string revisionSuffix = string.IsNullOrWhiteSpace(revision) ? string.Empty : $" at revision '{revision}'";
                throw new InvalidOperationException($"Failed listing files for Hugging Face repo '{repoId}'{revisionSuffix}: {error}");
            }

            return doc.RootElement.GetProperty("files")
                .EnumerateArray()
                .Select(x => x.GetString())
                .Where(x => !string.IsNullOrWhiteSpace(x))
                .Cast<string>()
                .ToList();
        }
        finally
        {
            TryDelete(payloadPath);
            TryDelete(scriptPath);
            TryDelete(resultPath);
        }
    }

    private static string ResolveRepoFileName(IReadOnlyList<string> repoFiles, CustomBaselineIncludeConfig include, BaselineQuants standardFamily)
    {
        if (!string.IsNullOrWhiteSpace(include.FileName))
        {
            string explicitName = include.FileName!.Trim();
            var match = repoFiles.FirstOrDefault(x => string.Equals(x, explicitName, StringComparison.OrdinalIgnoreCase));
            if (match == null)
                throw new InvalidOperationException($"Configured file '{explicitName}' was not found in the configured custom baseline repository.");

            if (!match.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Configured file '{explicitName}' is not a GGUF file.");

            return match;
        }

        string family = NormalizeSuffixToken(standardFamily.Names[0]);
        var matches = repoFiles
            .Where(x => x.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            .Where(x => NormalizeSuffixToken(Path.GetFileNameWithoutExtension(x)).EndsWith(family, StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (matches.Count == 0)
        {
            throw new InvalidOperationException(
                $"Could not auto-match a GGUF file for baseline family '{standardFamily.Names[0]}'. " +
                "Specify file_name explicitly in the YAML.");
        }

        if (matches.Count > 1)
        {
            throw new InvalidOperationException(
                $"Auto-match for baseline family '{standardFamily.Names[0]}' returned multiple files: {string.Join(", ", matches)}. " +
                "Specify file_name explicitly in the YAML.");
        }

        return matches[0];
    }

    private static string BuildCanonicalKey(string architectureFamilyName, string repoId, string fileName)
        => BaselineDefinitionResolver.BuildCustomCanonicalKey(architectureFamilyName, repoId, fileName);

    private static string DeriveShortSourceName(string repoId)
    {
        var owner = DeriveSourceOwner(repoId);
        if (string.IsNullOrWhiteSpace(owner))
            return "Custom";

        return char.ToUpperInvariant(owner[0]) + owner[1..];
    }

    private static string DeriveSourceOwner(string repoId)
    {
        if (string.IsNullOrWhiteSpace(repoId))
            return string.Empty;

        var parts = repoId.Split('/', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return parts.Length > 0 ? parts[0] : repoId;
    }

    private static string NormalizeSuffixToken(string value)
    {
        return value.Trim()
            .Replace("-", "_")
            .Replace(" ", string.Empty)
            .ToUpperInvariant();
    }

    private static void TryDelete(string path)
    {
        try
        {
            if (File.Exists(path))
                File.Delete(path);
        }
        catch
        {
        }
    }
}
