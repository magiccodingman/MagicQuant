using System.Diagnostics;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed record SelectedTensorRange(string TensorName, TensorInventoryLocation Location);

internal sealed class SelectedTensorGraphLoad
{
    private readonly IReadOnlyList<SelectedTensorRange> _ranges;

    private SelectedTensorGraphLoad(string recipeSha256, string primary, IReadOnlyList<SelectedTensorRange> ranges)
    {
        RecipeSha256 = recipeSha256;
        Primary = primary;
        _ranges = ranges;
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
        long directoryLength = store.GetDirectoryLength(recipe.PrimarySourceSha256);
        if (await TensorInventorySourceReader.HashPrefixAsync(primary.Path, directoryLength, ct) != recipe.DirectorySha256 ||
            !IsLive(primary))
            throw new InvalidDataException("Selected graph primary directory changed after indexing.");
        var ranges = new List<SelectedTensorRange>();
        foreach (var tensor in recipe.Entries)
        {
            if (tensor.BackingSourceSha256 == recipe.PrimarySourceSha256)
                continue;
            if (tensor.TensorName.IndexOfAny(['\t', '\r', '\n', '\'']) >= 0)
                throw new InvalidDataException("Tensor name cannot be represented in a selected loader receipt.");
            var backing = store.LocatePayload(tensor).FirstOrDefault(IsLive)
                ?? throw new InvalidDataException($"Missing selected payload for {tensor.TensorName}.");
            await backing.CopyVerifiedAsync(Stream.Null, ct);
            ranges.Add(new(tensor.TensorName, backing));
        }
        if (ranges.Count == 0)
            throw new InvalidDataException("A selected graph load needs at least one donor tensor.");
        return new(recipeSha256, primary.Path, ranges);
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

        var start = new NativeCommand(command.Executable, args).CreateStartInfo(environment);
        foreach (var key in start.Environment.Keys.Where(key =>
            key.StartsWith("MQ_GRAFT_", StringComparison.Ordinal) ||
            key.StartsWith("MQ_GROUP_", StringComparison.Ordinal) ||
            key.StartsWith("MQ_EVAL_", StringComparison.Ordinal)).ToArray())
            start.Environment.Remove(key);
        if (environment.TryGetValue("MQ_EVAL_POSITION_RECORD", out var trace))
            start.Environment["MQ_EVAL_POSITION_RECORD"] = trace;
        start.Environment["MQ_GRAFT_SELECTION"] = Path.GetFullPath(selectionPath);
        start.Environment["MQ_GRAFT_PREFETCH"] = "selected";
        start.Environment["LLAMA_GRAPH_REUSE_DISABLE"] = "1";
        return start;
    }

    public void VerifySuccessfulLoaderLog(string log)
    {
        var actual = log.Split('\n').Where(line =>
            line.Contains("llama_model_loader: tensor '", StringComparison.Ordinal) &&
            line.Contains("' overridden by ", StringComparison.Ordinal)).Select(line => line.TrimEnd('\r')).ToArray();
        if (actual.Length != _ranges.Count || _ranges.Any(range => actual.Count(line =>
                line.EndsWith($"tensor '{range.TensorName}' overridden by {range.Location.Path}", StringComparison.Ordinal)) != 1))
            throw new InvalidDataException("Selected loader receipts do not match the effective tensor recipe.");
    }

    private static bool IsLive(TensorInventoryLocation location)
    {
        var file = new FileInfo(location.Path);
        return file.Exists && file.Length == location.FileLength && file.LastWriteTimeUtc == location.LastWriteUtc;
    }
}
