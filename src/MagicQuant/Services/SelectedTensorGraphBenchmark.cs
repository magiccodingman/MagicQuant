using MagicQuant.Configuration;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

/// <summary>Runs a fresh selected load and seals its evidence before exposing metrics.</summary>
internal sealed class SelectedTensorGraphBenchmark(IProcessRunner runner)
{
    private sealed record PendingControl(string Identity, TensorGraphObservation Observation);

    internal static Task SavePendingControlAsync(string directory, string identity, TensorGraphObservation observation,
        CancellationToken ct) => BenchmarkEvidenceService.AtomicWriteAsync(
        Path.Combine(directory, "pending-control.json"), new PendingControl(identity, observation), ct);

    internal static async Task<TensorGraphObservation?> TryReadPendingControlAsync(string directory, string identity,
        TensorGraphEvaluationContract contract, CancellationToken ct)
    {
        try
        {
            string path = Path.Combine(directory, "pending-control.json");
            var pending = JsonSerializer.Deserialize<PendingControl>(await File.ReadAllTextAsync(path, ct));
            if (pending?.Observation is not { IntentionalRepeat: false } observation ||
                pending.Identity != identity || observation.ObservationId == Guid.Empty ||
                observation.ActualOffloadLayers != contract.ActualOffloadLayers)
                return null;
            string prefix = Path.Combine(directory, observation.ObservationId.ToString("N"));
            if (File.Exists(prefix + ".paired-control.json") ||
                await BenchmarkEvidenceService.HashGraphInputAsync(prefix + ".log", ct) != observation.LogSha256)
                return null;
            var trace = GraphPositionTrace.Read(await File.ReadAllBytesAsync(prefix + ".positions.0", ct));
            if (trace != observation.Trace || trace.CoordinatesSha256 != contract.CoordinatesSha256 ||
                ReadOrdinaryPrecisionMetrics(prefix + ".log", trace).Ppl != observation.Perplexity)
                return null;
            return observation;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    public async Task<TensorGraphObservation> MeasureAsync(
        SelectedTensorGraphLoad load, NativeCommand command, TensorGraphEvaluationContract contract,
        string attemptDirectory, IReadOnlyDictionary<string, string> environment, bool intentionalRepeat,
        CancellationToken ct)
    {
        _ = contract.Identify();
        if (contract.Route != TensorGraphEvaluationRoute.FreshSelected ||
            !string.Equals(load.RecipeSha256, contract.RecipeSha256, StringComparison.OrdinalIgnoreCase) ||
            contract.ActualOffloadLayers <= 0)
            throw new InvalidDataException("The contract does not describe the qualified selected GPU route.");

        if (contract.RuntimeToolchainSha256 is not string toolchain ||
            !DigestMatches(toolchain, await BenchmarkEvidenceService.ToolchainHashAtPathAsync(command.Executable, ct, exactFileIdentity: true)))
            throw new InvalidDataException("Selected benchmarking needs an exact executable and local runtime library receipt.");

        string corpus = ReadUniqueArgument(command, "-f", "--file");
        string reference = ReadUniqueArgument(command, "--kl-divergence-base");
        int? chunkLimit = null;
        if (command.Arguments.Contains("--chunks", StringComparer.Ordinal))
        {
            if (!int.TryParse(ReadUniqueArgument(command, "--chunks"), NumberStyles.None,
                    CultureInfo.InvariantCulture, out int chunks) || chunks < 1)
                throw new InvalidDataException("Selected benchmark needs a positive chunk limit.");
            chunkLimit = chunks;
        }
        if (command.Arguments.Count(arg => arg == "--kl-divergence") != 1 ||
            !DigestMatches(contract.CoordinatesSha256, await GraphReferenceCoordinates.ReadAsync(reference, chunkLimit, ct)) ||
            !(DigestMatches(contract.SettingsSha256, IdentifySettings(command, environment)) ||
              DigestMatches(contract.SettingsSha256, IdentifyPortableSettings(command, environment))) ||
            !DigestMatches(contract.CorpusSha256, await BenchmarkEvidenceService.HashGraphInputAsync(corpus, ct)) ||
            !DigestMatches(contract.ReferenceSha256, await BenchmarkEvidenceService.HashReferenceLogitsAsync(reference, ct)))
            throw new InvalidDataException("Selected benchmark inputs do not match the evaluation contract.");

        Directory.CreateDirectory(attemptDirectory);
        var id = Guid.NewGuid();
        string prefix = Path.Combine(attemptDirectory, id.ToString("N"));
        string tracePath = prefix + ".positions";
        string logPath = prefix + ".log";
        var processEnvironment = new Dictionary<string, string>(environment)
        {
            ["MQ_EVAL_POSITION_RECORD"] = tracePath,
        };
        var start = await load.BindAsync(command, contract.RuntimeSha256, prefix + ".tsv", processEnvironment, ct);
        var result = await runner.RunAsync(start, logPath, ct: ct);
        if (!result.Success)
            throw new InvalidDataException($"Selected benchmark exited with code {result.ExitCode}. See {logPath}.");

        if (environment.ContainsKey("MQ_PACED_READ_MIB") &&
            !result.CombinedOutput.Contains("paced-read: verified O_DIRECT", StringComparison.Ordinal))
            throw new InvalidDataException("Selected benchmark did not verify paced direct I/O.");

        load.VerifySuccessfulLoaderLog(result.CombinedOutput);
        await load.VerifyBackingAsync(ct);
        VerifyPlacement(result.CombinedOutput, contract);
        var trace = GraphPositionTrace.Read(await File.ReadAllBytesAsync(tracePath + ".0", ct));
        if (!string.Equals(trace.CoordinatesSha256, contract.CoordinatesSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Selected benchmark scored different token coordinates.");

        var metrics = ReadOrdinaryPrecisionMetrics(logPath, trace);

        if (!DigestMatches(toolchain, await BenchmarkEvidenceService.ToolchainHashAtPathAsync(command.Executable, ct, exactFileIdentity: true)) ||
            !DigestMatches(contract.CorpusSha256, await BenchmarkEvidenceService.HashGraphInputAsync(corpus, ct)) ||
            !DigestMatches(contract.ReferenceSha256, await BenchmarkEvidenceService.HashReferenceLogitsAsync(reference, ct)))
            throw new InvalidDataException("Selected benchmark inputs changed during evaluation.");

        return new(id, trace, metrics.Ppl, contract.ActualOffloadLayers,
            await BenchmarkEvidenceService.HashFileAsync(logPath, ct), DateTimeOffset.UtcNow, intentionalRepeat);
    }

    // Discovery compares the exact decimal reported by the ordinary runtime.
    // The positional trace keeps its independent higher-precision measurement.
    internal static MQ.DB.Models.PplMetrics ReadOrdinaryPrecisionMetrics(string logPath, GraphPositionTrace trace)
    {
        var metrics = BenchmarkLogParser.ParsePerplexity(logPath, allowMissingKld: false);
        if (!double.IsFinite(metrics.Ppl) || metrics.Ppl <= 0 ||
            metrics.Kld is not double kld || !double.IsFinite(kld) ||
            Math.Abs(kld - trace.MeanKld) > 0.000001)
            throw new InvalidDataException("Selected benchmark metrics disagree with its positional evidence.");
        return metrics;
    }

    internal static async Task<TensorGraphObservation?> FindReusableObservationAsync(TensorInventoryStore store,
        TensorGraphEvaluationContract contract, string attemptDirectory, CancellationToken ct)
    {
        foreach (var observation in store.FindEvaluations(contract, intentionalRepeat: false)
            .Where(item => !item.IntentionalRepeat))
        {
            string log = Path.Combine(attemptDirectory, observation.ObservationId.ToString("N") + ".log");
            try
            {
                await using var file = File.OpenRead(log);
                string digest = Convert.ToHexStringLower(await SHA256.HashDataAsync(file, ct));
                if (DigestMatches(observation.LogSha256, digest))
                    return observation;
            }
            catch (FileNotFoundException) { }
            catch (DirectoryNotFoundException) { }
        }
        return null;
    }

    public static string IdentifySettings(NativeCommand command, IReadOnlyDictionary<string, string> environment) =>
        Convert.ToHexStringLower(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(new
        {
            command.Arguments,
            Environment = environment.OrderBy(pair => pair.Key, StringComparer.Ordinal),
        })));

    // These three inputs have independent identities in the evaluation contract.
    // Keep the spelling, ordering and values of every other argument.
    internal static string IdentifyPortableSettings(NativeCommand command,
        IReadOnlyDictionary<string, string> environment)
    {
        string[] arguments = command.Arguments.ToArray();
        foreach (var (names, token) in new (string[] Names, string Token)[]
        {
            (["-m", "--model"], "<model-identity>"),
            (["-f", "--file"], "<corpus-identity>"),
            (["--kl-divergence-base"], "<reference-identity>"),
        })
        {
            _ = ReadUniqueArgument(command, names);
            int index = Array.FindIndex(arguments, arg => names.Contains(arg, StringComparer.Ordinal));
            arguments[index + 1] = token;
        }

        return BenchmarkEvidenceService.HashJson(new
        {
            Version = BenchmarkCommands.WithInheritedRocmBlasIdentity("content-addressed-graph-settings-v1"),
            Arguments = arguments,
            Environment = environment.OrderBy(pair => pair.Key, StringComparer.Ordinal),
        });
    }

    private static bool DigestMatches(string expected, string actual) =>
        string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase);

    private static string ReadUniqueArgument(NativeCommand command, params string[] names)
    {
        var positions = Enumerable.Range(0, command.Arguments.Count)
            .Where(i => names.Contains(command.Arguments[i], StringComparer.Ordinal)).ToArray();
        if (positions.Length != 1 || positions[0] + 1 >= command.Arguments.Count ||
            command.Arguments.Any(argument => names.Any(name => argument.StartsWith(name + "=", StringComparison.Ordinal))))
            throw new InvalidDataException("Selected benchmark requires explicit, unique corpus and reference arguments.");
        return command.Arguments[positions[0] + 1];
    }

    internal static string? ResolveRocmDeviceUuid(RuntimeHardwareConfig hardware)
    {
        if (hardware.BenchmarkRocmDeviceUuid is { } explicitUuid)
            return explicitUuid;
        if (!OperatingSystem.IsLinux() || hardware.BenchmarkGpuIndex is > 0 ||
            new[] { "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL" }
                .Any(key => Environment.GetEnvironmentVariable(key) is { } value && value != "0"))
            return null;

        string? visible = Environment.GetEnvironmentVariable("ROCR_VISIBLE_DEVICES");
        if (visible != null && visible != "0")
            return ResolveRocmPlacement(visible) == null ? null : visible;

        const string devices = "/sys/class/drm";
        try
        {
            var identities = Directory.EnumerateDirectories(devices, "card*")
                .Select(card => Path.Combine(card, "device", "unique_id"))
                .Where(File.Exists)
                .Select(path => "GPU-" + File.ReadAllText(path).Trim())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Take(2).ToArray();
            return identities.Length == 1 && ResolveRocmPlacement(identities[0]) != null ? identities[0] : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    internal static string? ResolveRocmPlacement(string? uuid, string devices = "/sys/class/drm")
    {
        if (!OperatingSystem.IsLinux() || uuid == null || !uuid.StartsWith("GPU-", StringComparison.OrdinalIgnoreCase) ||
            !Directory.Exists(devices))
            return null;

        var addresses = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string card in Directory.EnumerateDirectories(devices, "card*"))
        {
            string device = Path.Combine(card, "device");
            string id = Path.Combine(device, "unique_id");
            if (!File.Exists(id))
                continue;
            try
            {
                if (!string.Equals(File.ReadAllText(id).Trim(), uuid[4..], StringComparison.OrdinalIgnoreCase))
                    continue;
                var target = Directory.ResolveLinkTarget(device, returnFinalTarget: true);
                if (target != null && Regex.IsMatch(target.Name, @"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$",
                        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
                    addresses.Add(target.Name);
            }
            catch (IOException)
            {
                // A disappearing device cannot attest placement.
            }
        }

        return addresses.Count == 1 ? addresses.Single() : null;
    }

    internal static void VerifyPlacement(string log, TensorGraphEvaluationContract contract)
    {
        var devices = Regex.Matches(log,
            @"llama_prepare_model_devices: using device [^\r\n]*\(([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\)",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        if (devices.Count == 0 || devices.Any(device =>
                !string.Equals(device.Groups[1].Value, contract.ExecutionPlacement, StringComparison.OrdinalIgnoreCase)) ||
            BenchmarkLogParser.ReadActualOffloadLayers(log.Split('\n')) != contract.ActualOffloadLayers)
            throw new InvalidDataException("Benchmark did not execute on the qualified GPU and offload depth.");
    }
}
