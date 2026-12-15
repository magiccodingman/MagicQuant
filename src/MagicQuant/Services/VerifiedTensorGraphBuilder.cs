using MagicQuant.Helpers;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed class VerifiedTensorGraphBuilder(PythonManager python, TensorInventoryStore store, IndexedTensorSource source,
    string inventoryDirectory)
{
    private readonly GgufMetadataReader _primaryMetadata = new(python);
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(string Metadata, string Geometry), TensorRecipeLayout> _nativeLayouts = new();

    public async Task<(TensorRecipe Recipe, IndexedTensorSource Artifact)?> TryBuildAsync(string architecture,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames, int threads,
        string output, string workingDirectory, CancellationToken ct, bool scratchWriterHeld = false)
    {
        var recipe = await TryResolveAsync(architecture, plannedTypes, protectedNames, threads, workingDirectory, ct);
        if (recipe == null)
            return null;
        var artifact = await new TensorRecipeExporter(python, store)
            .ExportAsync(recipe.Sha256, output, workingDirectory, ct, scratchWriterHeld);
        return (recipe, artifact);
    }

    public async Task<(SelectedTensorGraphLoad Load, TensorRecipeLayout Layout)> PrepareSelectedAsync(
        TensorRecipe recipe, string workingDirectory, CancellationToken ct, QualifiedGraphConstruction? construction = null,
        IReadOnlyDictionary<string, string>? preferredDonors = null, NativeTensorMetadata? nativeMetadata = null)
    {
        using var trace = PipelineTrace.Begin("graph.prepare-selected", recipe.Sha256);
        SelectedTensorGraphLoad load;
        using (PipelineTrace.Begin("graph.descriptor-lookup"))
            load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, ct, preferredDonors);
        TensorRecipeLayout layout;
        bool usesAttestedSize = false;
        using (PipelineTrace.Begin("graph.serialized-layout"))
        {
            if (construction is { HasStandaloneProof: true } proof &&
                store.FindSourceLength(proof.StandaloneArtifactSha256!) is long nativeBytes)
            {
                long payloadBytes = recipe.Entries.Sum(entry => entry.Length);
                if (payloadBytes <= 0 || nativeBytes <= payloadBytes)
                    throw new InvalidDataException("The attested standalone size is inconsistent with the recipe payloads.");
                layout = new TensorRecipeLayout(nativeBytes, payloadBytes);
                usesAttestedSize = true;
            }
            else
            {
                layout = await MeasureSelectedLayoutAsync(recipe, workingDirectory, nativeMetadata, ct);
            }
        }
        trace?.SetOutcome(new { layout.TensorPayloadBytes, layout.SerializedBytes, usesAttestedSize });
        return (load, layout);
    }

    private async Task<TensorRecipeLayout> MeasureSelectedLayoutAsync(TensorRecipe recipe, string workingDirectory,
        NativeTensorMetadata? nativeMetadata, CancellationToken ct)
    {
        using var trace = PipelineTrace.Begin("graph.layout-template");
        bool matchesPrimary = recipe.PrimarySourceSha256 == source.Sha256 &&
            recipe.DirectorySha256 == source.DirectorySha256 && recipe.Entries.Count == source.Tensors.Count;
        (string Metadata, string Geometry)? templateKey = nativeMetadata != null && matchesPrimary
            ? (nativeMetadata.Sha256, BenchmarkEvidenceService.HashJson(recipe.Entries
                .OrderBy(entry => entry.TensorName, StringComparer.Ordinal)
                .Select(entry => new { entry.TensorName, entry.Shape })))
            : null;
        if (templateKey is { } key && _nativeLayouts.TryGetValue(key, out var template))
        {
            if (recipe.Entries.Any(entry => entry.Length <= 0) ||
                await BenchmarkEvidenceService.HashGraphInputAsync(nativeMetadata!.Path, ct) != nativeMetadata.Sha256 ||
                await TensorInventorySourceReader.HashPrefixAsync(TensorRecipeExporter.LocatePrimary(store, recipe),
                    source.Tensors.Min(tensor => tensor.Offset), ct) != recipe.DirectorySha256)
                throw new InvalidDataException("Graph layout inputs differ from the verified header template.");

            // GGUF tensor names and dimensions determine directory field widths.
            // Types and offsets are fixed-width fields. Only padded payload lengths vary.
            long paddedPayload = recipe.Entries.Sum(entry => checked(
                (entry.Length + template.Alignment - 1) / template.Alignment * template.Alignment));
            trace?.SetOutcome(new { route = "reused-header", template.Alignment });
            return template with { SerializedBytes = checked(template.AlignedHeaderBytes + paddedPayload),
                TensorPayloadBytes = recipe.Entries.Sum(entry => entry.Length) };
        }

        var layout = await new TensorRecipeExporter(python, store)
            .MeasureLayoutAsync(recipe.Sha256, workingDirectory, ct, nativeMetadata);
        if (templateKey is { } measuredKey && layout.ProjectedMetadataSha256 != null &&
            layout.Alignment > 0 && layout.AlignedHeaderBytes > 0 && _nativeLayouts.Count < 64)
            _nativeLayouts.TryAdd(measuredKey, layout);
        trace?.SetOutcome(new { route = "measured-header", layout.Alignment });
        return layout;
    }

    internal Task<QualifiedGraphConstruction> IdentifyConstructionAsync(string policy,
        IReadOnlyList<string> options, int threads, CancellationToken ct) =>
        QualifiedGraphConstruction.IdentifyAsync(source.Sha256, policy, options, threads, ct);

    internal async Task RetainNativeOutputAsync(string path, QualifiedGraphConstruction construction,
        GgufTensorReadResult authoritative, string work, CancellationToken ct)
    {
        using var trace = PipelineTrace.Begin("graph.retain-native-fallback");
        var metadata = await new GgufMetadataReader(python).ReadAsync(path, work, ct, fingerprintProtectedPayloads: false);
        var indexed = await TensorInventorySourceReader.ReadAsync(path, metadata, ct);
        var original = source.Tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
        bool Changed(IndexedTensor tensor) =>
            !original.TryGetValue(tensor.Name, out var initial) ||
            (initial.Type, initial.Shape, initial.Sha256) != (tensor.Type, tensor.Shape, tensor.Sha256);
        var changed = indexed.Tensors.Where(Changed).ToArray();
        if (changed.Any(tensor => authoritative.ProtectedTensors.ContainsKey(tensor.Name)))
            throw new InvalidDataException("Native fallback changed a source-immutable tensor.");
        if (changed.Length == 0)
            return;
        var backing = await new DurableTensorPayloadStore(python, store).RetainAsync(indexed, changed,
            Path.Combine(inventoryDirectory, "encoded-packs"), work, ct);
        if (indexed.Tensors.Count != original.Count ||
            indexed.Tensors.Any(tensor => !original.TryGetValue(tensor.Name, out var prior) || prior.Shape != tensor.Shape))
        {
            trace?.SetOutcome(new { recipe = false, reason = "native-output-changed-inventory-or-shape", tensors = changed.Length });
            return;
        }

        var recipe = store.ComposeRecipe(source.Sha256, backing,
            authoritative.ProtectedTensors.Keys.ToHashSet(StringComparer.Ordinal));
        string receipt = ConstructionRecipePath(construction);
        Directory.CreateDirectory(Path.GetDirectoryName(receipt)!);
        using var claim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync($"native-construction:{receipt}", ct);
        if (File.Exists(receipt))
        {
            if (System.Text.Json.JsonSerializer.Deserialize<string>(await File.ReadAllTextAsync(receipt, ct)) != recipe.Sha256)
                throw new InvalidDataException("The same native construction produced a different retained recipe.");
        }
        else
        {
            await BenchmarkEvidenceService.AtomicWriteAsync(receipt, recipe.Sha256, ct);
            DurablePublication.SyncDirectory(Path.GetDirectoryName(receipt)!);
        }
        trace?.SetOutcome(new { recipe = recipe.Sha256, tensors = changed.Length });
    }

    internal async Task<TensorRecipe?> FindRetainedConstructionAsync(QualifiedGraphConstruction construction,
        IReadOnlyDictionary<string, string> plannedTypes, CancellationToken ct)
    {
        string receipt = ConstructionRecipePath(construction);
        if (!File.Exists(receipt))
            return null;
        string? key = System.Text.Json.JsonSerializer.Deserialize<string>(await File.ReadAllTextAsync(receipt, ct));
        var recipe = key == null ? null : store.ReadRecipe(key);
        if (recipe?.PrimarySourceSha256 != source.Sha256 || recipe.Entries.Count != plannedTypes.Count ||
            recipe.Entries.Any(entry => plannedTypes.GetValueOrDefault(entry.TensorName) != entry.Type))
            return null;
        return recipe;
    }

    private string ConstructionRecipePath(QualifiedGraphConstruction construction) =>
        Path.Combine(inventoryDirectory, "native-constructions", construction.NativeInvocationSha256 + ".recipe");

    internal async Task<(TensorRecipe Recipe, IReadOnlyDictionary<string, string> Donors)?> TryComposeCalibratedAsync(
        string architecture, IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames,
        string quantizer, string? matrix, int threads, string workingDirectory, CancellationToken ct,
        SemaphoreSlim? cpuPermit = null, string? nativePolicy = null)
    {
        using var trace = PipelineTrace.Begin("graph.compose-calibrated");
        if (!OperatingSystem.IsLinux() || plannedTypes.Count != source.Tensors.Count ||
            source.Tensors.Any(tensor => !plannedTypes.ContainsKey(tensor.Name)))
        {
            trace?.SetOutcome(new { reason = "unsupported-runtime-or-incomplete-native-plan" });
            return null;
        }

        var changes = source.Tensors.Where(tensor => plannedTypes[tensor.Name] != tensor.Type).ToArray();
        var rejected = changes.FirstOrDefault(tensor => protectedNames.Contains(tensor.Name) ||
            !CalibratedDenseEncodingScope.Supports(tensor, plannedTypes[tensor.Name]));
        if (rejected != null)
        {
            string reason = protectedNames.Contains(rejected.Name) ? "protected-tensor-changed" : "unsupported-native-row-geometry";
            trace?.SetOutcome(new { reason, tensor = rejected.Name, type = plannedTypes[rejected.Name] });
            return null;
        }

        string library = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(quantizer))!, "libggml-base.so");
        if (changes.Length > 0 && !File.Exists(library))
        {
            trace?.SetOutcome(new { reason = "missing-native-encoder-library" });
            return null;
        }

        IReadOnlyDictionary<string, string> encodings = changes.Length == 0
            ? new Dictionary<string, string>(StringComparer.Ordinal)
            : await new CalibratedDensePackEncoder(python, store).ResolveAsync(source, architecture,
                plannedTypes, protectedNames, library, matrix,
                await BenchmarkEvidenceService.ToolchainHashAtPathAsync(quantizer, ct, exactFileIdentity: true),
                threads, Path.Combine(inventoryDirectory, "encoded-packs"), workingDirectory, ct,
                cpuPermit: cpuPermit, nativePolicy: nativePolicy);
        var recipe = store.ComposeRecipe(source.Sha256, encodings, protectedNames);
        trace?.SetOutcome(new { recipe = recipe.Sha256, encoded = encodings.Count });
        return (recipe, encodings);
    }

    public async Task<(TensorRecipe Recipe, QualifiedGraphConstruction Proof, IReadOnlyDictionary<string, string>? PreferredDonors)?> TryResolveQualifiedAsync(IReadOnlyList<SelectedGraphQualification> qualifications,
        string executable, string policy, IReadOnlyList<string> options, IReadOnlyDictionary<string, string> sourceTypes,
        IReadOnlySet<string> protectedNames, System.Text.Json.JsonElement protectedOptions,
        int threads, string workingDirectory, CancellationToken ct, string? calibratedMatrix = null,
        SemaphoreSlim? cpuPermit = null)
    {
        using var trace = PipelineTrace.Begin("graph.resolve-construction");
        if (!qualifications.Any(item => item.Construction is { HasStandaloneProof: true }))
        {
            trace?.SetOutcome(new { reason = "no-standalone-attestation" });
            return null;
        }

        QualifiedGraphConstruction construction;
        using (PipelineTrace.Begin("graph.identify-native-invocation"))
            construction = await IdentifyConstructionAsync(policy, options, threads, ct);
        var qualification = qualifications.FirstOrDefault(item =>
            item.Construction is { HasStandaloneProof: true } candidate && candidate.MatchesInvocation(construction));
        if (qualification?.Construction is not { } proof)
        {
            trace?.SetOutcome(new { reason = "native-invocation-mismatch" });
            return null;
        }

        TensorRecipe? recipe;
        using (PipelineTrace.Begin("graph.recipe-lookup"))
            recipe = store.ReadRecipe(qualification.Selected.RecipeSha256);
        if (recipe == null)
        {
            trace?.SetOutcome(new { reason = "missing-inventory-recipe", recipe = qualification.Selected.RecipeSha256 });
            return null;
        }
        string primaryPath = TensorRecipeExporter.LocatePrimary(store, recipe);
        TensorRecipe? verified;
        using (PipelineTrace.Begin("graph.verify-construction"))
            verified = await VerifyQualifiedRecipeAsync(recipe, primaryPath, proof, executable, policy, options,
                sourceTypes, protectedNames, protectedOptions, workingDirectory, ct);
        if (verified == null)
        {
            trace?.SetOutcome(new { reason = "carrier-metadata-or-policy-mismatch", recipe = recipe.Sha256 });
            return null;
        }

        IReadOnlyDictionary<string, string>? preferredDonors = null;
        if (calibratedMatrix != null)
        {
            var expected = verified.Entries.ToDictionary(entry => entry.TensorName, StringComparer.Ordinal);
            var effectiveTypes = expected.ToDictionary(pair => pair.Key, pair => pair.Value.Type, StringComparer.Ordinal);
            // Admit only the independently qualified dense classes. All other exact
            // recipes preserve their existing verified backing and scoring route.
            if (source.Tensors.All(t => effectiveTypes[t.Name] == t.Type ||
                (!protectedNames.Contains(t.Name) &&
                 CalibratedDenseEncodingScope.Supports(t, effectiveTypes[t.Name]))))
            {
                string library = Path.Combine(Path.GetDirectoryName(executable)!, "libggml-base.so");
                if (File.Exists(library))
                {
                    preferredDonors = await new CalibratedDensePackEncoder(python, store).ResolveAsync(source, "lfm3",
                        effectiveTypes, protectedNames, library, calibratedMatrix,
                        await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true),
                        threads, Path.Combine(inventoryDirectory, "encoded-packs"), workingDirectory, ct,
                        expected.ToDictionary(pair => pair.Key, pair => pair.Value.PayloadSha256, StringComparer.Ordinal),
                        cpuPermit);
                }
            }
        }

        trace?.SetOutcome(new { route = "attested", recipe = verified.Sha256 });
        return (verified, proof, preferredDonors);
    }

    internal async Task<string?> TryResolveRetainedProbeAsync(
        IReadOnlyList<SelectedGraphQualification> qualifications, string policy, IReadOnlyList<string> options,
        int threads, CancellationToken ct)
    {
        var invocation = await IdentifyConstructionAsync(policy, options, threads, ct);
        var qualification = qualifications.FirstOrDefault(item =>
            item.Construction is { HasStandaloneProof: true } proof && proof.MatchesInvocation(invocation));
        if (qualification == null ||
            store.ReadRecipe(qualification.Selected.RecipeSha256) is not { } recipe)
            return null;

        return await TryResolveVerifiedStandaloneAsync(qualification, recipe, ct);
    }

    internal async Task<string?> TryResolveVerifiedStandaloneAsync(SelectedGraphQualification qualification,
        TensorRecipe recipe, CancellationToken ct, long? expectedSerializedBytes = null)
    {
        if (qualification.Construction is not { HasStandaloneProof: true } construction ||
            qualification.Selected.RecipeSha256 != recipe.Sha256)
            return null;
        qualification.Verify(store, qualification.Selected);
        foreach (var location in store.Locate(construction.StandaloneArtifactSha256!, recipe.Entries[0].TensorName))
        {
            if (!File.Exists(location.Path) ||
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct) is not { } stamp ||
                !store.IsVerifiedLocation(location.Path, stamp, construction.StandaloneArtifactSha256!))
                continue;

            if (expectedSerializedBytes is long expected)
            {
                if (store.ReadVerifiedSource(location.Path, stamp) is not { } retained || retained.Length != expected ||
                    retained.Sha256 != construction.StandaloneArtifactSha256)
                    continue;
                TensorRecipeExporter.VerifyPayloads(recipe, retained);
            }

            var directory = store.GetDirectoryIdentity(location.SourceSha256);
            if (await TensorInventorySourceReader.HashPrefixAsync(location.Path, directory.Length, ct) == directory.Sha256 &&
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct) == stamp)
                return location.Path;
        }

        return null;
    }

    internal async Task<string?> TryResolveExactCompositionStandaloneAsync(TensorRecipe recipe, TensorRecipeLayout layout,
        string workingDirectory, CancellationToken ct)
    {
        if (layout.ProjectedMetadataSha256 is not string projectedMetadata)
            return null;

        foreach (string path in store.FindVerifiedPaths(layout.SerializedBytes))
        {
            try
            {
                if (!File.Exists(path) || await BenchmarkEvidenceService.ReadLinuxFileStampAsync(path, ct) is not string stamp ||
                    store.ReadVerifiedSource(path, stamp) is not { } retained || retained.Length != layout.SerializedBytes)
                    continue;
                TensorRecipeExporter.VerifyPayloads(recipe, retained);
                if (await TensorInventorySourceReader.HashPrefixAsync(path, retained.Tensors[0].Offset, ct) != retained.DirectorySha256)
                    continue;
                var metadata = await _primaryMetadata.ReadAsync(path, workingDirectory, ct, fingerprintProtectedPayloads: false,
                    fingerprintMetadata: true);
                if (metadata.Error == null && metadata.MetadataSha256 == projectedMetadata &&
                    await BenchmarkEvidenceService.ReadLinuxFileStampAsync(path, ct) == stamp)
                    return path;
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
            {
                // A stale or mismatched retained artifact cannot serve as the control.
            }
        }
        return null;
    }

    private async Task<TensorRecipe?> VerifyQualifiedRecipeAsync(TensorRecipe recipe, string primaryPath, QualifiedGraphConstruction proof, string executable, string policy,
        IReadOnlyList<string> options, IReadOnlyDictionary<string, string> sourceTypes,
        IReadOnlySet<string> protectedNames, System.Text.Json.JsonElement protectedOptions,
        string workingDirectory, CancellationToken ct)
    {
        var metadata = await _primaryMetadata.ReadAsync(primaryPath, workingDirectory, ct, protectedNames: protectedNames,
            fingerprintProtectedPayloads: false, fingerprintMetadata: true, readProtectedOptions: true,
            reuseUnchangedDirectory: true);
        if (metadata.MetadataSha256 != proof.CarrierMetadataSha256 ||
            !System.Text.Json.JsonElement.DeepEquals(protectedOptions, metadata.ProtectedOptions))
            return null;
        var effective = recipe.Entries.ToDictionary(entry => entry.TensorName, StringComparer.Ordinal);
        var authoritative = source.Tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
        if (protectedNames.Any(name => !effective.TryGetValue(name, out var entry) ||
            !authoritative.TryGetValue(name, out var original) ||
            entry.Type != original.Type || entry.Shape != original.Shape ||
            entry.Length != original.Length || entry.PayloadSha256 != original.Sha256))
            throw new InvalidDataException("The qualified graph changes an immutable source payload.");

        var planned = await NativeTensorPolicyPlanner.ResolveAsync(executable, source.Path, policy, options, sourceTypes, ct);
        if (NativeTensorPolicyPlanner.FindDifferences(planned,
                effective.ToDictionary(pair => pair.Key, pair => pair.Value.Type, StringComparer.Ordinal)).Length != 0 ||
            effective.Any(pair => !authoritative.TryGetValue(pair.Key, out var tensor) ||
                !MatchesQualifiedShape(tensor, pair.Value)))
            return null;
        return recipe;
    }

    internal static void VerifyNativeControlPayloads(TensorRecipe recipe, IndexedTensorSource artifact)
    {
        var native = artifact.Tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
        if (native.Count != recipe.Entries.Count || recipe.Entries.Any(entry =>
                !native.TryGetValue(entry.TensorName, out var tensor) || entry.Type != tensor.Type ||
                entry.Length != tensor.Length || entry.PayloadSha256 != tensor.Sha256 ||
                !MatchesQualifiedShape(tensor, entry)))
            throw new InvalidDataException("The attested native control changed the recipe payloads or geometry.");
    }

    internal static bool MatchesQualifiedShape(IndexedTensor source, TensorRecipeEntry effective) =>
        source.Shape == effective.Shape ||
        (source.Type == "F32" && effective.Type == "F32" && source.Length == effective.Length &&
         source.Sha256 == effective.PayloadSha256 && source.Shape == effective.Shape + ",1");

    public async Task<TensorRecipe?> TryResolveAsync(string architecture,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames, int threads,
        string workingDirectory, CancellationToken ct)
    {
        var changed = EligibleChanges(architecture, source.Tensors, plannedTypes, protectedNames);
        if (changed == null)
            return null;

        string revision = $"sha256:{source.Sha256}";
        string toolchain = await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true);
        var overrides = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var tensor in changed)
        {
            var request = NativeTensorPackEncoder.CreateRequest(source, revision, tensor, plannedTypes[tensor.Name],
                toolchain, matrixSha256: null, threads);
            var known = store.FindEncoding(request);
            var encoding = known.FirstOrDefault(candidate => File.Exists(candidate.Path));
            if (encoding == null)
            {
                if (known.Count == 0)
                    return null;
                encoding = await new NativeTensorPackEncoder(python, store).EncodeDenseAsync(source, revision,
                    tensor.Name, plannedTypes[tensor.Name], matrixPath: null, threads,
                    Path.Combine(inventoryDirectory, "encoded-packs"), workingDirectory, ct,
                    expectedPayloadSha256: known[0].Tensor.Sha256);
            }
            overrides.Add(tensor.Name, encoding.SourceSha256);
        }

        return store.ComposeRecipe(source.Sha256, overrides, protectedNames);
    }

    internal static IReadOnlyList<IndexedTensor>? EligibleChanges(string architecture, IReadOnlyList<IndexedTensor> tensors,
        IReadOnlyDictionary<string, string> plannedTypes, IReadOnlySet<string> protectedNames)
    {
        if (architecture != "lfm3" || tensors.Count != plannedTypes.Count)
            return null;
        var changed = new List<IndexedTensor>();
        foreach (var tensor in tensors)
        {
            if (!plannedTypes.TryGetValue(tensor.Name, out string? type))
                return null;
            if (type == tensor.Type)
                continue;
            // Scope the first production route to the byte-qualified, uncalibrated witness.
            if (tensor.Name != "blk.0.ffn_down.weight" || tensor.Type != "BF16" ||
                tensor.Shape != "7680,2048" || type != "Q8_0" || protectedNames.Contains(tensor.Name))
                return null;
            changed.Add(tensor);
        }
        return changed.Count == 1 ? changed : null;
    }
}
