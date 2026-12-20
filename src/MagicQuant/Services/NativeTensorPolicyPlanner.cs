using System.Text.RegularExpressions;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal static partial class NativeTensorPolicyPlanner
{
    [GeneratedRegex(@"^\[\s*(?<ordinal>\d+)/\s*(?<total>\d+)\]\s+(?<name>.+?)\s+-\s+\[[^\]]+\],\s*type\s*=\s*(?<input>\w+),\s*size\s*=\s*\d+(?:\.\d+)? MiB(?:\s*->\s*\d+(?:\.\d+)? MiB\s*\((?<target>\w+)\))?\s*$", RegexOptions.CultureInvariant)]
    private static partial Regex TensorRow();

    [GeneratedRegex(@"^\[\s*\d+/\s*\d+\]", RegexOptions.CultureInvariant)]
    private static partial Regex TensorRowPrefix();

    public static async Task<IReadOnlyDictionary<string, string>> ResolveAsync(string executable,
        string inputGguf, string policy, IReadOnlyList<string> nativeOptions,
        IReadOnlyDictionary<string, string> sourceTypes, CancellationToken ct) =>
        (await ResolvePlanAsync(executable, inputGguf, policy, nativeOptions, sourceTypes, null, ct)).Types;

    internal sealed record Plan(IReadOnlyDictionary<string, string> Types, NativeTensorMetadata? Metadata,
        IReadOnlySet<string> MissingCalibration);

    private sealed record StoredPlan(Dictionary<string, string> Types, string[] Missing, string? Header);

    internal static async Task<Plan> ResolvePlanAsync(
        string executable, string inputGguf, string policy, IReadOnlyList<string> nativeOptions,
        IReadOnlyDictionary<string, string> sourceTypes, string? metadataDirectory, CancellationToken ct)
    {
        if (MQ.DB.Cache.ModelMagicQuantDirectory is not string root ||
            LinuxEvidenceFileStamp.Read(inputGguf) is not string stamp ||
            Config.Current.QualifiedRehearsal != null || nativeOptions.Any(arg => arg == "--tensor-type-file"))
            return await ExecuteAsync(executable, inputGguf, policy, nativeOptions, sourceTypes, metadataDirectory, ct);

        var arguments = nativeOptions.ToArray();
        for (int i = 0; i + 1 < arguments.Length; ++i)
            if (arguments[i] == "--imatrix")
                arguments[i + 1] = await BenchmarkEvidenceService.HashGraphInputAsync(arguments[i + 1], ct);
        var key = new
        {
            // Alias shape-only knowledge. Actual mutation detection below always uses the live stamp.
            stamp = BenchmarkEvidenceService.PriorPlanStamp(inputGguf, stamp) ?? stamp,
            policy, arguments, Source = Path.GetFullPath(inputGguf),
            Toolchain = await BenchmarkEvidenceService.ToolchainHashAtPathAsync(executable, ct, exactFileIdentity: true),
            SourceTypes = sourceTypes.OrderBy(t => t.Key, StringComparer.Ordinal)
        };
        string HeaderPath(string sha) => Path.Combine(root, "DerivedEvidence", "headers", sha + ".gguf");
        var plan = await DerivedEvidenceCache.GetAsync("native-plan-v1", key, async () =>
        {
            var resolved = await ExecuteAsync(executable, inputGguf, policy, nativeOptions, sourceTypes, metadataDirectory, ct);
            if (LinuxEvidenceFileStamp.Read(inputGguf) != stamp)
                throw new IOException("Native source changed during planning.");
            if (resolved.Metadata is { } header)
            {
                string path = HeaderPath(header.Sha256);
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                if (!File.Exists(path) || await BenchmarkEvidenceService.HashGraphInputAsync(path, ct) != header.Sha256)
                {
                    string temporary = path + "." + Guid.NewGuid().ToString("N");
                    try
                    {
                        File.Copy(header.Path, temporary);
                        File.Move(temporary, path, true);
                    }
                    finally { File.Delete(temporary); }
                }
            }
            return new StoredPlan(new(resolved.Types), resolved.MissingCalibration.ToArray(), resolved.Metadata?.Sha256);
        }, ct, async hit => metadataDirectory == null || (hit.Header is { Length: 64 } hash &&
            hash.All(Uri.IsHexDigit) && File.Exists(HeaderPath(hash)) &&
            await BenchmarkEvidenceService.HashGraphInputAsync(HeaderPath(hash), ct) == hash));
        var metadata = metadataDirectory != null && plan.Header is string sha ? new NativeTensorMetadata(HeaderPath(sha), sha) : null;
        return new(plan.Types, metadata, plan.Missing.ToHashSet(StringComparer.Ordinal));
    }

    private static async Task<Plan> ExecuteAsync(
        string executable, string inputGguf, string policy, IReadOnlyList<string> nativeOptions,
        IReadOnlyDictionary<string, string> sourceTypes, string? metadataDirectory, CancellationToken ct)
    {
        const string metadataVariable = "MQ_GRAPH_NATIVE_HEADER";
        var start = new NativeCommand(executable, ["--dry-run", .. nativeOptions, inputGguf, policy]).CreateStartInfo();
        start.Environment.Remove(metadataVariable);
        string? sidecar = null;
        if (metadataDirectory != null)
        {
            Directory.CreateDirectory(metadataDirectory);
            sidecar = Path.GetFullPath(Path.Combine(metadataDirectory, $"native-gguf-metadata-{Guid.NewGuid():N}.gguf"));
            start.Environment[metadataVariable] = sidecar;
        }
        var result = await new ProcessRunner().RunAsync(start, ct: ct);
        if (!result.Success)
            throw new InvalidOperationException($"Native quantization dry run failed with exit code {result.ExitCode}.\n{result.StdErr}");
        string diagnostics = result.StdOut + "\n" + result.StdErr;
        var types = Parse(diagnostics, sourceTypes);
        var metadata = sidecar != null && File.Exists(sidecar)
            ? new NativeTensorMetadata(sidecar, await BenchmarkEvidenceService.HashGraphInputAsync(sidecar, ct))
            : null;
        return new(types, metadata, ParseMissingCalibration(diagnostics));
    }

    [GeneratedRegex(@"llama_model_quantize_impl:\s+(?<count>\d+) quantizable tensors have no imatrix data:\s*$",
        RegexOptions.CultureInvariant)]
    private static partial Regex MissingCalibrationHeader();

    [GeneratedRegex(@"llama_model_quantize_impl:\s+(?<tensor>[A-Za-z0-9_.-]+)\s*$",
        RegexOptions.CultureInvariant)]
    private static partial Regex MissingCalibrationRow();

    internal static IReadOnlySet<string> ParseMissingCalibration(string log)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        using var reader = new StringReader(log);
        while (reader.ReadLine() is { } line)
        {
            var header = MissingCalibrationHeader().Match(line);
            if (!header.Success)
                continue;
            if (!int.TryParse(header.Groups["count"].Value, out int count))
                throw new InvalidDataException("Native importance coverage count is invalid.");
            for (int i = 0; i < count; i++)
            {
                var row = MissingCalibrationRow().Match(reader.ReadLine() ?? string.Empty);
                if (!row.Success || !names.Add(row.Groups["tensor"].Value))
                    throw new InvalidDataException("Native importance coverage report is incomplete.");
            }
        }
        return names;
    }

    // Mirrors the native per-tensor requirement, which is stronger than the
    // nominal recipe family and is evaluated after all configured overrides.
    internal static bool RequiresCalibration(string type, string policy) => type.ToUpperInvariant() switch
    {
        "IQ3_XXS" or "IQ2_XXS" or "IQ2_XS" or "IQ2_S" or "IQ1_M" or "IQ1_S" => true,
        "Q2_K" => policy.Equals("Q2_K_S", StringComparison.OrdinalIgnoreCase),
        _ => false,
    };

    internal static Dictionary<string, string> ResolveMissingCalibrationPreservation(Plan plan,
        IReadOnlyDictionary<string, string> source, string policy)
    {
        return plan.MissingCalibration.Where(name => plan.Types.TryGetValue(name, out var target) &&
                source.TryGetValue(name, out var origin) &&
                !target.Equals(origin, StringComparison.OrdinalIgnoreCase) && RequiresCalibration(target, policy))
            .Order(StringComparer.Ordinal)
            .ToDictionary(name => name, name => source[name], StringComparer.Ordinal);
    }

    internal static string[] FindDifferences(IReadOnlyDictionary<string, string> predicted,
        IReadOnlyDictionary<string, string> actual) =>
        predicted.Keys.Union(actual.Keys, StringComparer.Ordinal)
            .Where(name => !predicted.TryGetValue(name, out var expected) || !actual.TryGetValue(name, out var observed) ||
                !string.Equals(expected, observed, StringComparison.OrdinalIgnoreCase))
            .Order(StringComparer.Ordinal)
            .ToArray();

    internal static IReadOnlyDictionary<string, string> Parse(string log,
        IReadOnlyDictionary<string, string> sourceTypes)
    {
        var types = new Dictionary<string, string>(StringComparer.Ordinal);
        var ordinals = new HashSet<int>();
        using var reader = new StringReader(log);
        while (reader.ReadLine() is { } line)
        {
            line = line.TrimStart();
            if (!TensorRowPrefix().IsMatch(line))
                continue;
            var row = TensorRow().Match(line);
            if (!row.Success || !int.TryParse(row.Groups["ordinal"].Value, out int ordinal) ||
                !int.TryParse(row.Groups["total"].Value, out int total) || total != sourceTypes.Count ||
                ordinal < 1 || ordinal > total || !ordinals.Add(ordinal))
                throw new InvalidDataException($"Unexpected tensor row in native quantization plan: {line}");

            string name = row.Groups["name"].Value;
            string input = row.Groups["input"].Value;
            var target = row.Groups["target"];
            if (!sourceTypes.TryGetValue(name, out var indexedType) ||
                !string.Equals(input, indexedType, StringComparison.OrdinalIgnoreCase) ||
                !types.TryAdd(name, (target.Success ? target.Value : input).ToUpperInvariant()))
                throw new InvalidDataException($"Native plan tensor conflicts with input inventory: {name}");
        }
        if (types.Count == 0 || types.Count != sourceTypes.Count)
            throw new InvalidDataException("Native quantizer did not emit a complete exact type plan.");
        return types;
    }
}
