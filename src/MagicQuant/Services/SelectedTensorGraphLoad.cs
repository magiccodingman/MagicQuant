using System.Diagnostics;
using System.Security.Cryptography;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed record SelectedTensorRange(string TensorName, TensorInventoryLocation Location);

internal sealed class SelectedTensorGraphLoad
{
    private readonly IReadOnlyList<SelectedTensorRange> _ranges;
    private readonly TensorInventoryLocation _primaryLocation;
    private readonly string? _primaryStamp;

    private sealed record BackingDirectory(TensorInventoryLocation Location, long Length, string Sha256);

    private readonly IReadOnlyList<BackingDirectory> _directories;

    private SelectedTensorGraphLoad(string recipeSha256, TensorInventoryLocation primary, string? primaryStamp,
        IReadOnlyList<SelectedTensorRange> ranges, IReadOnlyList<BackingDirectory> directories)
    {
        RecipeSha256 = recipeSha256;
        Primary = primary.Path;
        _primaryLocation = primary;
        _primaryStamp = primaryStamp;
        _ranges = ranges;
        _directories = directories;
    }

    public string RecipeSha256 { get; }
    public string Primary { get; }

    public static async Task<SelectedTensorGraphLoad> PrepareAsync(TensorInventoryStore store,
        string recipeSha256, CancellationToken ct)
    {
        var recipe = store.ReadRecipe(recipeSha256)
            ?? throw new InvalidDataException("Selected graph recipe was not found.");
        var primary = store.Locate(recipe.PrimarySourceSha256, recipe.Entries[0].TensorName)
            .FirstOrDefault(IsLive) ?? throw new InvalidDataException("Selected graph primary is missing or changed.");
        var primaryDirectory = store.GetDirectoryIdentity(primary.SourceSha256);
        if (primaryDirectory.Sha256 != recipe.DirectorySha256)
            throw new InvalidDataException("Selected graph primary directory does not match the recipe.");
        var ranges = new List<SelectedTensorRange>();
        foreach (var tensor in recipe.Entries)
        {
            if (tensor.BackingSourceSha256 == recipe.PrimarySourceSha256)
                continue;
            if (tensor.TensorName.IndexOfAny(['\t', '\r', '\n', '\'']) >= 0)
                throw new InvalidDataException("Tensor name cannot be represented in a selected loader receipt.");
            var backing = store.LocatePayload(tensor).FirstOrDefault(IsLive)
                ?? throw new InvalidDataException($"Missing selected payload for {tensor.TensorName}.");
            ranges.Add(new(tensor.TensorName, backing));
        }
        if (ranges.Count == 0)
            throw new InvalidDataException("A selected graph load needs at least one donor tensor.");
        var directories = ranges.Select(range => range.Location).Prepend(primary)
            .DistinctBy(location => location.Path, StringComparer.Ordinal).Select(location =>
            {
                var directory = store.GetDirectoryIdentity(location.SourceSha256);
                return new BackingDirectory(location, directory.Length, directory.Sha256);
            }).ToArray();
        if (ranges.Any(range => !directories.Any(directory => directory.Location.Path == range.Location.Path &&
                directory.Location.SourceSha256 == range.Location.SourceSha256)))
            throw new InvalidDataException("Selected graph references conflicting content at one backing path.");
        string? primaryStamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(primary.Path, ct);
        if (primaryStamp == null || !store.IsVerifiedLocation(primary.Path, primaryStamp, primary.SourceSha256))
        {
            await VerifyPrimaryDigestAsync(primary, ct);
            if (primaryStamp != null)
            {
                if (await BenchmarkEvidenceService.ReadLinuxFileStampAsync(primary.Path, ct) != primaryStamp)
                    throw new InvalidDataException("Selected graph primary changed while verifying its digest.");
                store.RecordVerifiedLocation(primary, primaryStamp);
            }
        }
        var load = new SelectedTensorGraphLoad(recipeSha256, primary, primaryStamp, ranges, directories);
        await load.VerifyBackingAsync(ct);
        return load;
    }

    public async Task<ProcessStartInfo> BindAsync(NativeCommand command, string executableSha256,
        string selectionPath, IReadOnlyDictionary<string, string> environment, CancellationToken ct)
    {
        string observed = await BenchmarkEvidenceService.HashFileAsync(command.Executable, ct);
        if (!string.Equals(executableSha256, observed, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Selected loading requires the qualified binary digest.");
        var args = command.Arguments.ToList();
        if (args.Count < 2 || args[0] != "-m" || Path.GetFullPath(args[1]) != Primary ||
            args.Skip(2).Any(arg => arg is "-m" or "--model" or "--shard" ||
                arg.StartsWith("--model=", StringComparison.Ordinal) || arg.StartsWith("--shard=", StringComparison.Ordinal)))
            throw new InvalidDataException("Selected graph command does not uniquely identify its pinned primary.");

        var donors = _ranges.Select(range => range.Location.Path).Distinct(StringComparer.Ordinal).ToArray();
        var donorSlots = donors.Select((path, index) => (path, index))
            .ToDictionary(pair => pair.path, pair => pair.index, StringComparer.Ordinal);
        foreach (var donor in donors)
            args.AddRange(["--shard", donor]);
        string[] lines = _ranges.Select(range =>
            FormattableString.Invariant($"{range.TensorName}\t{donorSlots[range.Location.Path]}")).ToArray();
        await using (var file = new FileStream(selectionPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
        await using (var writer = new StreamWriter(file))
            foreach (var line in lines)
                await writer.WriteLineAsync(line.AsMemory(), ct);

        await VerifyPrimaryIdentityAsync(ct);
        var start = new NativeCommand(command.Executable, args).CreateStartInfo(environment);
        ClearSelectedEnvironment(start);
        if (environment.TryGetValue("ROCR_VISIBLE_DEVICES", out var uuid) && uuid.StartsWith("GPU-", StringComparison.Ordinal))
            BenchmarkCommands.PinRocmDevice(start, uuid);
        if (environment.TryGetValue("MQ_EVAL_POSITION_RECORD", out var trace))
            start.Environment["MQ_EVAL_POSITION_RECORD"] = trace;
        start.Environment["MQ_GRAFT_SELECTION"] = Path.GetFullPath(selectionPath);
        start.Environment["MQ_GRAFT_PREFETCH"] = "selected";
        start.Environment["LLAMA_GRAPH_REUSE_DISABLE"] = "1";
        return start;
    }

    internal static void ClearSelectedEnvironment(ProcessStartInfo start)
    {
        foreach (var key in start.Environment.Keys.Where(key =>
            key.StartsWith("MQ_GRAFT_", StringComparison.Ordinal) ||
            key.StartsWith("MQ_GROUP_", StringComparison.Ordinal) ||
            key.StartsWith("MQ_EVAL_", StringComparison.Ordinal)).ToArray())
            start.Environment.Remove(key);
    }

    internal async Task VerifyBackingAsync(CancellationToken ct)
    {
        await VerifyPrimaryIdentityAsync(ct);
        foreach (var (location, extent, sha256) in _directories)
        {
            if (!IsLive(location) || await TensorInventorySourceReader.HashPrefixAsync(location.Path, extent, ct) != sha256 ||
                !IsLive(location))
                throw new InvalidDataException("Selected graph backing directory changed after indexing.");
        }
        foreach (var range in _ranges)
            await range.Location.CopyVerifiedAsync(Stream.Null, ct);
    }

    private async Task VerifyPrimaryIdentityAsync(CancellationToken ct)
    {
        if (_primaryStamp == null)
            await VerifyPrimaryDigestAsync(_primaryLocation, ct);
        else if (await BenchmarkEvidenceService.ReadLinuxFileStampAsync(Primary, ct) != _primaryStamp)
            throw new InvalidDataException("Selected graph primary changed after preparation.");
    }

    private static async Task VerifyPrimaryDigestAsync(TensorInventoryLocation location, CancellationToken ct)
    {
        await using var input = new FileStream(location.Path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
        if (input.Length != location.FileLength ||
            Convert.ToHexStringLower(await SHA256.HashDataAsync(input, ct)) != location.SourceSha256 ||
            !IsLive(location))
            throw new InvalidDataException("Selected graph primary failed its indexed file digest.");
    }

    public void VerifySuccessfulLoaderLog(string log)
    {
        var actual = log.Split('\n').Select(line => line.TrimEnd('\r'))
            .Where(line => line.Contains("llama_model_loader: tensor '", StringComparison.Ordinal) &&
                line.Contains("' overridden by ", StringComparison.Ordinal)).ToArray();
        // Fit probing and the final load can each emit the complete override
        // directory. Every pass must agree on all names and backing files.
        if (actual.Length == 0 || actual.Length % _ranges.Count != 0 || _ranges.Any(range => actual.Count(line =>
                line.EndsWith($"tensor '{range.TensorName}' overridden by {range.Location.Path}", StringComparison.Ordinal))
                != actual.Length / _ranges.Count))
            throw new InvalidDataException("Selected loader receipts do not match the effective tensor recipe.");
    }

    private static bool IsLive(TensorInventoryLocation location)
    {
        var file = new FileInfo(location.Path);
        return file.Exists && file.Length == location.FileLength && file.LastWriteTimeUtc == location.LastWriteUtc;
    }
}
