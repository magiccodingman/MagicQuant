using MagicQuant.Helpers;

namespace MagicQuant.Services;

internal sealed class VerifiedTensorGraphBuilder(PythonManager python, TensorInventoryStore store, IndexedTensorSource source,
    string inventoryDirectory)
{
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
        TensorRecipe recipe, string workingDirectory, CancellationToken ct)
    {
        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, ct);
        var layout = await new TensorRecipeExporter(python, store).MeasureLayoutAsync(recipe.Sha256, workingDirectory, ct);
        return (load, layout);
    }

    internal Task<QualifiedGraphConstruction> IdentifyConstructionAsync(string policy,
        IReadOnlyList<string> options, int threads, CancellationToken ct) =>
        QualifiedGraphConstruction.IdentifyAsync(source.Sha256, policy, options, threads, ct);

    public async Task<(TensorRecipe Recipe, QualifiedGraphConstruction Proof)?> TryResolveQualifiedAsync(IReadOnlyList<SelectedGraphQualification> qualifications,
        string executable, string policy, IReadOnlyList<string> options, IReadOnlyDictionary<string, string> sourceTypes,
        IReadOnlySet<string> protectedNames, System.Text.Json.JsonElement protectedOptions,
        int threads, string workingDirectory, CancellationToken ct, string? calibratedMatrix = null)
    {
        if (!qualifications.Any(item => item.Construction is { HasStandaloneProof: true }))
            return null;
        var construction = await IdentifyConstructionAsync(policy, options, threads, ct);
        var qualification = qualifications.FirstOrDefault(item =>
            item.Construction is { HasStandaloneProof: true } candidate && candidate.MatchesInvocation(construction));
        if (qualification?.Construction is not { } proof)
            return null;

        var recipe = store.ReadRecipe(qualification.Selected.RecipeSha256);
        if (recipe == null)
            return null;
        var primary = new GgufMetadataReader(python);
        string primaryPath = TensorRecipeExporter.LocatePrimary(store, recipe);
        var verified = await VerifyQualifiedRecipeAsync(recipe, primary, primaryPath, proof, executable, policy, options,
            sourceTypes, protectedNames, protectedOptions, workingDirectory, ct);
        if (verified == null)
            return null;

        if (calibratedMatrix != null)
        {
            var expected = verified.Entries.ToDictionary(entry => entry.TensorName, StringComparer.Ordinal);
            var effectiveTypes = expected.ToDictionary(pair => pair.Key, pair => pair.Value.Type, StringComparer.Ordinal);
            // Admit only the independently qualified dense classes. All other exact
            // recipes preserve their existing verified backing and scoring route.
            if (source.Tensors.All(t => effectiveTypes[t.Name] == t.Type ||
                (!protectedNames.Contains(t.Name) &&
                 CalibratedDenseEncodingScope.Supports("lfm3", t, effectiveTypes[t.Name]))))
            {
                string library = Path.Combine(Path.GetDirectoryName(executable)!, "libggml-base.so");
                if (File.Exists(library))
                {
                    await new CalibratedDensePackEncoder(python, store).ResolveAsync(source, "lfm3",
                        effectiveTypes, protectedNames, library, calibratedMatrix,
                        await BenchmarkEvidenceService.ToolchainHashAsync("llama-quantize", ct, exactFileIdentity: true),
                        threads, Path.Combine(inventoryDirectory, "encoded-packs"), workingDirectory, ct,
                        expected.ToDictionary(pair => pair.Key, pair => pair.Value.PayloadSha256, StringComparer.Ordinal));
                }
            }
        }

        return (verified, proof);
    }

    internal async Task<string?> TryResolveRetainedProbeAsync(
        IReadOnlyList<SelectedGraphQualification> qualifications, string policy, IReadOnlyList<string> options,
        int threads, CancellationToken ct)
    {
        var invocation = await IdentifyConstructionAsync(policy, options, threads, ct);
        var qualification = qualifications.FirstOrDefault(item =>
            item.Construction is { HasStandaloneProof: true } proof && proof.MatchesInvocation(invocation));
        if (qualification?.Construction is not { } construction ||
            store.ReadRecipe(qualification.Selected.RecipeSha256) is not { } recipe)
            return null;

        qualification.Verify(store, qualification.Selected);
        foreach (var location in store.Locate(construction.StandaloneArtifactSha256!, recipe.Entries[0].TensorName))
        {
            if (!File.Exists(location.Path) ||
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct) is not { } stamp ||
                !store.IsVerifiedLocation(location.Path, stamp, construction.StandaloneArtifactSha256!))
                continue;

            var directory = store.GetDirectoryIdentity(location.SourceSha256);
            if (await TensorInventorySourceReader.HashPrefixAsync(location.Path, directory.Length, ct) == directory.Sha256 &&
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct) == stamp)
                return location.Path;
        }

        return null;
    }

    private async Task<TensorRecipe?> VerifyQualifiedRecipeAsync(TensorRecipe recipe, GgufMetadataReader reader,
        string primaryPath, QualifiedGraphConstruction proof, string executable, string policy,
        IReadOnlyList<string> options, IReadOnlyDictionary<string, string> sourceTypes,
        IReadOnlySet<string> protectedNames, System.Text.Json.JsonElement protectedOptions,
        string workingDirectory, CancellationToken ct)
    {
        var metadata = await reader.ReadAsync(primaryPath, workingDirectory, ct, protectedNames: protectedNames,
            fingerprintProtectedPayloads: false, fingerprintMetadata: true, readProtectedOptions: true);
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
