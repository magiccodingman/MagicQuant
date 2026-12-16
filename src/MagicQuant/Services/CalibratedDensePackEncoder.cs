using System.Text.Json;
using MagicQuant.Helpers;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed class CalibratedDensePackEncoder(PythonManager python, TensorInventoryStore store)
{
    private static readonly EncodingDemandReservations Demands = new();
    private static readonly EncodingWorkingSetBudget WorkingSets = new(
        () => HostEvaluatorBudget.ReadLinuxAvailableBytes(Config.Current.Hardware.SelectedHostPressureTargetPercent ?? 90));

    internal async Task<IReadOnlyDictionary<string, string>> ResolveAsync(IndexedTensorSource source,
        string architecture, IReadOnlyDictionary<string, string> types, IReadOnlySet<string> protectedNames,
        string library, string? matrix, string encoderIdentity, int threads, string packDirectory,
        string workingDirectory, CancellationToken ct,
        IReadOnlyDictionary<string, string>? expectedPayloads = null, SemaphoreSlim? cpuPermit = null,
        string? nativePolicy = null, IReadOnlySet<string>? approvedPackedReencodes = null)
    {
        using var trace = PipelineTrace.Begin("encoding.calibrated-batch");
        if (!OperatingSystem.IsLinux() || threads < 1 || types.Count != source.Tensors.Count ||
            source.Tensors.Any(t => !types.ContainsKey(t.Name)))
            throw new InvalidDataException("The calibrated dense plan does not match the prepared source.");

        var changed = source.Tensors.Where(t => types[t.Name] != t.Type).ToArray();
        if (changed.Any(t => protectedNames.Contains(t.Name) ||
            !CalibratedDenseEncodingScope.Supports(t, types[t.Name],
                allowPacked: approvedPackedReencodes?.Contains(t.Name) == true)))
            throw new InvalidDataException("The calibrated plan changes a protected or unsupported tensor.");

        string? matrixSha = matrix == null ? null : await BenchmarkEvidenceService.HashGraphInputAsync(matrix, ct);
        string librarySha = await BenchmarkEvidenceService.HashGraphInputAsync(library, ct);
        string recipeEncoder = BenchmarkEvidenceService.HashJson(new { encoderIdentity, librarySha });
        string Options(IndexedTensor tensor) => BenchmarkEvidenceService.HashJson(new
        {
            Method = tensor.Type is "NVFP4" or "MXFP4" ? "native-row-packed-retained-scales-v1" : "native-row-imatrix-v3",
            threads,
            // Only this policy changes whether a Q2_K tensor requires matrix data.
            RequireQ2KMatrix = string.Equals(nativePolicy, "Q2_K_S", StringComparison.OrdinalIgnoreCase),
        });
        var contracts = changed.ToDictionary(t => t.Name, t => new TensorEncodingContract(source.Sha256,
            $"sha256:{source.Sha256}", t.Name, t.Sha256, types[t.Name], recipeEncoder, Options(t), matrixSha, []),
            StringComparer.Ordinal);

        var resolved = new Dictionary<string, string>(StringComparer.Ordinal);
        await ResolveExistingAsync(contracts.Values.ToArray());
        int initiallyReady = resolved.Count;
        if (trace != null)
        {
            long unchangedBytes = source.Tensors.Where(t => types[t.Name] == t.Type).Sum(t => t.Length);
            long changedBytes = changed.Sum(t => CalibratedDenseEncodingScope.PayloadBytes(t, types[t.Name]));
            long readyEncodedBytes = changed.Where(t => resolved.ContainsKey(t.Name))
                .Sum(t => CalibratedDenseEncodingScope.PayloadBytes(t, types[t.Name]));
            PipelineTrace.Event("brrr.calibrated-readiness", new
            {
                boundary = "first-verified-encoding-lookup",
                requiredLogicalBytes = unchangedBytes + changedBytes,
                unchangedSourceBytes = unchangedBytes,
                readyEncodedBytes,
                requiredEncodingContracts = changed.Length,
                readyEncodingContracts = initiallyReady,
                unresolvedEncodingBytes = changedBytes - readyEncodedBytes,
                sourceSha256 = source.Sha256,
                encodingDemands = changed.Select(tensor => new
                {
                    contract = contracts[tensor.Name].Identify().Sha256,
                    bytes = CalibratedDenseEncodingScope.PayloadBytes(tensor, types[tensor.Name]),
                }).ToArray(),
            });
        }
        if (resolved.Count == changed.Length)
        {
            trace?.SetOutcome(new { hits = resolved.Count, misses = 0, bytes = 0 });
            return resolved;
        }

        // Claim only missing encodings. A disjoint plan can proceed while a
        // competing request for the same contract waits for pack publication.
        var unresolved = contracts.Values.Where(contract => !resolved.ContainsKey(contract.TensorName)).ToArray();
        IDisposable encodingClaim;
        using (var queue = PipelineTrace.Begin("queue.encoding-contracts"))
        {
            encodingClaim = await Demands.AcquireAsync(unresolved.Select(contract => contract.Identify().Sha256), ct);
            queue?.SetOutcome(new { requests = unresolved.Length });
        }
        using var claim = encodingClaim;
        await ResolveExistingAsync(unresolved, adoptWitnessedPayloads: architecture == "qwen4exp" && expectedPayloads != null);
        var missing = changed.Where(t => !resolved.ContainsKey(t.Name)).ToArray();
        if (trace != null)
        {
            PipelineTrace.Event("brrr.calibrated-demand", new
            {
                boundary = "after-contract-admission",
                resolvedAfterInitialLookup = resolved.Count - initiallyReady,
                encodingContracts = missing.Length,
                logicalEncodingBytes = missing.Sum(t => CalibratedDenseEncodingScope.PayloadBytes(t, types[t.Name])),
            });
        }
        if (missing.Length == 0)
        {
            trace?.SetOutcome(new { hits = resolved.Count, misses = 0, bytes = 0 });
            return resolved;
        }

        Directory.CreateDirectory(packDirectory);
        string stage = DurableTensorPayloadStore.NewStagePath(packDirectory);
        using var stageClaim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync(
            DurableTensorPayloadStore.StageKey(stage), ct);
        // The writer emits a minimal GGUF directory. Round each payload to
        // its alignment and allow space for UTF-8 names and metadata.
        long estimate = checked(65536 + missing.Sum(tensor =>
        {
            long payload = CalibratedDenseEncodingScope.PayloadBytes(tensor, types[tensor.Name]);
            return checked((payload + 31) / 32 * 32 + 128 + System.Text.Encoding.UTF8.GetByteCount(tensor.Name));
        }));
        long diskBudget = ScratchCapacityReservations.BudgetForSource(source.Length,
            Config.Current.Hardware.ScratchCapacityMultiplier);
        ScratchCapacityReservations.Reservation stagedBytes;
        using (var writerTrace = PipelineTrace.Begin("queue.encoding-writer"))
        {
            stagedBytes = await ScratchCapacityReservations.AcquireStagingAsync(stage, estimate, diskBudget, ct);
            writerTrace?.SetOutcome(new { estimate, diskBudget, durableDestination = true });
        }
        using var capacityLease = stagedBytes;
        string work = Path.Combine(workingDirectory, $"dense-{Guid.NewGuid():N}");
        Directory.CreateDirectory(work);
        try
        {
            string script = Path.Combine(work, "encode.py");
            using (var resource = typeof(CalibratedDensePackEncoder).Assembly
                       .GetManifestResourceStream("MagicQuant.TensorGraph.encode_dense.py")
                   ?? throw new InvalidOperationException("Calibrated dense encoder resource is missing."))
            await using (var output = File.Create(script))
                await resource.CopyToAsync(output, ct);

            string input = Path.Combine(work, "input.json");
            string? timing = trace != null ? Path.Combine(work, "timing.json") : null;
            await File.WriteAllTextAsync(input, JsonSerializer.Serialize(new
            {
                Architecture = architecture,
                Source = source.Path,
                Matrix = matrix,
                RequireQ2KMatrix = string.Equals(nativePolicy, "Q2_K_S", StringComparison.OrdinalIgnoreCase),
                Library = library,
                Output = stage,
                Threads = threads,
                Timing = timing,
                Tensors = missing.Select(t => new { t.Name, Type = types[t.Name], SourceSha256 = t.Sha256 })
            }), ct);
            if (cpuPermit != null)
            {
                using (PipelineTrace.Begin("queue.encoding-cpu"))
                    await cpuPermit.WaitAsync(ct);
            }
            try
            {
                // The native worker hashes one mapped source tensor at a time and
                // allocates its encoded output plus bounded FP32 row batches.
                ulong workingSet = checked((ulong)missing.Max(tensor =>
                    checked(tensor.Length + CalibratedDenseEncodingScope.PayloadBytes(tensor, types[tensor.Name])))
                    + 192UL * 1024 * 1024);
                IDisposable memory;
                using (var queue = PipelineTrace.Begin("queue.encoding-host"))
                {
                    memory = await WorkingSets.AcquireAsync(workingSet, ct);
                    queue?.SetOutcome(new { reservedBytes = workingSet });
                }

                using (memory)
                    await python.RunPythonScriptAsync(script, [input], ct: ct);
            }
            finally
            {
                cpuPermit?.Release();
            }
            var metadata = await new GgufMetadataReader(python).ReadAsync(stage, work, ct,
                fingerprintProtectedPayloads: false);
            var indexed = await TensorInventorySourceReader.ReadAsync(stage, metadata, ct);
            var plan = missing.ToDictionary(t => t.Name, StringComparer.Ordinal);
            if (indexed.Tensors.Count != plan.Count || indexed.Tensors.Any(t =>
                !plan.TryGetValue(t.Name, out var original) || original.Shape != t.Shape || types[t.Name] != t.Type))
                throw new InvalidDataException("The encoded pack does not match the admitted tensor plan.");

            if (indexed.Length > estimate)
                throw new InvalidDataException("The encoded pack exceeded its staging estimate.");
            foreach (var tensor in indexed.Tensors)
                VerifyExpectedPayload(tensor, expectedPayloads);

            if ((matrix != null && matrixSha != await BenchmarkEvidenceService.HashGraphInputAsync(matrix, ct)) ||
                librarySha != await BenchmarkEvidenceService.HashGraphInputAsync(library, ct))
                throw new InvalidDataException("The calibrated encoder or imatrix changed during encoding.");

            var backing = await new DurableTensorPayloadStore(python, store).RetainAsync(indexed,
                indexed.Tensors, packDirectory, work, ct, contracts);
            foreach (var (name, sourceSha) in backing)
                resolved.Add(name, sourceSha);
            if (trace != null)
            {
                JsonElement? native = null;
                try
                {
                    using var nativeTiming = JsonDocument.Parse(await File.ReadAllTextAsync(timing!, ct));
                    native = nativeTiming.RootElement.Clone();
                }
                catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
                {
                    // A missing diagnostic never invalidates an attested pack.
                }
                trace.SetOutcome(new { hits = changed.Length - missing.Length, misses = missing.Length,
                    bytes = indexed.Tensors.Sum(tensor => tensor.Length), native });
            }
            return resolved;
        }
        finally
        {
            File.Delete(stage);
            Directory.Delete(work, recursive: true);
        }

        async Task ResolveExistingAsync(TensorEncodingContract[] requests, bool adoptWitnessedPayloads = false)
        {
            var locationsByTensor = store.FindEncodingBatch(requests);
            var trustedPacks = new Dictionary<(string Path, string Source), string?>();
            foreach (var contract in requests)
            {
                ct.ThrowIfCancellationRequested();
                var known = await FindKnownAsync(locationsByTensor[contract]);
                if (known != null)
                {
                    VerifyExpectedPayload(known.Tensor, expectedPayloads);
                    resolved.Add(contract.TensorName, known.SourceSha256);
                }
            }

            var adopted = new List<(TensorEncodingContract Contract, TensorInventoryLocation Location)>();
            if (adoptWitnessedPayloads)
            {
                var entries = changed.Where(tensor => !resolved.ContainsKey(tensor.Name)).Select(tensor =>
                    new TensorRecipeEntry(tensor.Name, source.Sha256, types[tensor.Name], tensor.Shape,
                        CalibratedDenseEncodingScope.PayloadBytes(tensor, types[tensor.Name]), expectedPayloads![tensor.Name]));
                var byName = store.LocatePayloadBatch(entries);
                foreach (var contract in requests.Where(contract => !resolved.ContainsKey(contract.TensorName)))
                {
                    ct.ThrowIfCancellationRequested();
                    var known = await FindKnownAsync(byName[contract.TensorName]);
                    if (known == null)
                        continue;
                    VerifyExpectedPayload(known.Tensor, expectedPayloads);
                    adopted.Add((contract, known));
                }
            }

            foreach (var (key, stamp) in trustedPacks)
                if (stamp != null && await BenchmarkEvidenceService.ReadLinuxFileStampAsync(key.Path, ct) != stamp)
                    throw new IOException("A verified calibrated pack changed during recipe preparation.");

            foreach (var group in adopted.GroupBy(item => item.Location.SourceSha256, StringComparer.Ordinal))
            {
                store.RegisterEncodings(group.Key, group.Select(item => (item.Contract, item.Location.Tensor.Name)).ToArray());
                foreach (var item in group)
                    resolved.Add(item.Contract.TensorName, group.Key);
            }
            if (adopted.Count > 0)
                PipelineTrace.Event("encoding.adopt-witnessed-payloads", new { count = adopted.Count,
                    bytes = adopted.Sum(item => item.Location.Tensor.Length) });

            async Task<TensorInventoryLocation?> FindKnownAsync(IEnumerable<TensorInventoryLocation> choices)
            {
                var locations = choices.ToArray();
                foreach (var candidate in locations)
                {
                    var key = (candidate.Path, candidate.SourceSha256);
                    if (!trustedPacks.TryGetValue(key, out var stamp))
                    {
                        stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(candidate.Path, ct);
                        if (stamp != null && !store.IsVerifiedLocation(candidate.Path, stamp, candidate.SourceSha256))
                            stamp = null;
                        trustedPacks.Add(key, stamp);
                    }
                    if (stamp != null)
                        return candidate;
                }
                return await NativeTensorPackEncoder.FindVerifiedEncodingAsync(locations, ct);
            }
        }
    }

    private static void VerifyExpectedPayload(IndexedTensor tensor, IReadOnlyDictionary<string, string>? expected)
    {
        if (expected != null && (!expected.TryGetValue(tensor.Name, out string? hash) || hash != tensor.Sha256))
            throw new InvalidDataException($"Calibrated encoding differs from the verified ordinary payload for '{tensor.Name}'.");
    }
}
