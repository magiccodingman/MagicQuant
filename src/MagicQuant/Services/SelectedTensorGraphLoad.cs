using System.Diagnostics;
using System.Security.Cryptography;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
using MagicQuant.Runtime;

namespace MagicQuant.Services;

internal sealed record SelectedTensorRange(string TensorName, TensorInventoryLocation Location);

internal sealed class SelectedTensorGraphLoad
{
    private readonly IReadOnlyList<SelectedTensorRange> _ranges;
    private readonly TensorInventoryLocation _primaryLocation;
    private readonly string? _primaryStamp;

    private sealed record BackingDirectory(TensorInventoryLocation Location, long Length, string Sha256,
        string? VerifiedFileStamp = null);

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
        string recipeSha256, CancellationToken ct, IReadOnlyDictionary<string, string>? preferredDonors = null)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("graph.prepare-selected");
        var recipe = store.ReadRecipe(recipeSha256)
            ?? throw new InvalidDataException("Selected graph recipe was not found.");
        var primary = store.Locate(recipe.PrimarySourceSha256, recipe.Entries[0].TensorName)
            .FirstOrDefault(IsLive) ?? throw new InvalidDataException("Selected graph primary is missing or changed.");
        var primaryDirectory = store.GetDirectoryIdentity(primary.SourceSha256);
        if (primaryDirectory.Sha256 != recipe.DirectorySha256)
            throw new InvalidDataException("Selected graph primary directory does not match the recipe.");
        var directories = new Dictionary<string, BackingDirectory>(StringComparer.Ordinal)
        {
            [primary.Path] = new(primary, primaryDirectory.Length, primaryDirectory.Sha256)
        };
        await VerifyDirectoryAsync(directories[primary.Path], ct);
        var ranges = new List<SelectedTensorRange>();
        int preferredRanges = 0;
        var donors = store.LocateRecipeDonors(recipe);
        foreach (var tensor in recipe.Entries)
        {
            if (tensor.BackingSourceSha256 == recipe.PrimarySourceSha256)
                continue;
            if (tensor.TensorName.IndexOfAny(['\t', '\r', '\n', '\'']) >= 0)
                throw new InvalidDataException("Tensor name cannot be represented in a selected loader receipt.");
            var eligible = donors[tensor.TensorName];
            string? preferred = preferredDonors?.GetValueOrDefault(tensor.TensorName);
            if (preferred != null)
                eligible = eligible.OrderByDescending(location => location.SourceSha256 == preferred);
            var backing = await FindVerifiedDonorAsync(store, tensor.TensorName, eligible, directories, ct);
            if (backing.SourceSha256 == preferred)
                preferredRanges++;
            ranges.Add(new(tensor.TensorName, backing));
        }
        if (ranges.Count == 0)
            throw new InvalidDataException("A selected graph load needs at least one donor tensor.");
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
        trace?.SetOutcome(new { ranges = ranges.Count, preferredRanges, donorFiles = directories.Count - 1 });
        return new SelectedTensorGraphLoad(recipeSha256, primary, primaryStamp, ranges, directories.Values.ToArray());
    }

    private static async Task<TensorInventoryLocation> FindVerifiedDonorAsync(TensorInventoryStore store,
        string tensorName, IEnumerable<TensorInventoryLocation> donors,
        Dictionary<string, BackingDirectory> directories, CancellationToken ct)
    {
        Exception? rejected = null;
        foreach (var location in donors
            .DistinctBy(item => (item.Path, item.SourceSha256, item.LastWriteUtc)))
        {
            ct.ThrowIfCancellationRequested();
            if (!IsLive(location))
                continue;
            try
            {
                if (!directories.TryGetValue(location.Path, out var directory))
                {
                    var identity = store.GetDirectoryIdentity(location.SourceSha256);
                    string? stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(location.Path, ct);
                    if (stamp != null && !store.IsVerifiedLocation(location.Path, stamp, location.SourceSha256))
                        stamp = null;
                    directory = new(location, identity.Length, identity.Sha256, stamp);
                    await VerifyDirectoryAsync(directory, ct);
                    await VerifyBackingStampAsync(directory, ct);
                }
                else if (directory.Location.SourceSha256 != location.SourceSha256)
                {
                    continue;
                }

                if (directory.VerifiedFileStamp == null)
                    await location.CopyVerifiedAsync(Stream.Null, ct);
                directories.TryAdd(location.Path, directory);
                return location;
            }
            catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException or
                FileNotFoundException or DirectoryNotFoundException)
            {
                rejected ??= ex;
            }
        }

        throw new InvalidDataException($"No selected payload passed verification for {tensorName}.", rejected);
    }

    internal void AdviseDonorPrefetch(long maximumBytes, CancellationToken ct)
    {
        if (!OperatingSystem.IsLinux() || maximumBytes <= 0)
            return;

        using var trace = PipelineTrace.Begin("graph.prefetch-donors");
        long requested = 0;
        int failures = 0;
        foreach (var donor in _ranges.GroupBy(range => range.Location.Path, StringComparer.Ordinal))
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                using var handle = File.OpenHandle(donor.Key, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                foreach (var range in donor.OrderBy(range => range.Location.Tensor.Offset))
                {
                    ct.ThrowIfCancellationRequested();
                    long count = Math.Min(maximumBytes - requested, range.Location.Tensor.Length);
                    if (count <= 0)
                        break;
                    requested += count;
                    if (Advise(handle, range.Location.Tensor.Offset, count, 3) != 0) // POSIX_FADV_WILLNEED
                        failures++;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or EntryPointNotFoundException)
            {
                failures++;
            }

            if (requested >= maximumBytes)
                break;
        }
        trace?.SetOutcome(new { requested, failures, policy = "posix-willneed-donor-only" });
    }

    [DllImport("libc", EntryPoint = "posix_fadvise64")]
    private static extern int Advise(SafeFileHandle handle, long offset, long length, int advice);

    public async Task<ProcessStartInfo> BindAsync(NativeCommand command, string executableSha256,
        string selectionPath, IReadOnlyDictionary<string, string> environment, CancellationToken ct)
    {
        string observed = await BenchmarkEvidenceService.HashGraphInputAsync(command.Executable, ct);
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
        foreach (var directory in _directories)
            await VerifyBackingStampAsync(directory, ct);
        var start = new NativeCommand(command.Executable, args).CreateStartInfo(environment);
        ClearSelectedEnvironment(start);
        if (environment.TryGetValue("ROCR_VISIBLE_DEVICES", out var uuid) && uuid.StartsWith("GPU-", StringComparison.Ordinal))
            BenchmarkCommands.PinRocmDevice(start, uuid);
        if (environment.TryGetValue("MQ_EVAL_POSITION_RECORD", out var trace))
            start.Environment["MQ_EVAL_POSITION_RECORD"] = trace;
        start.Environment["MQ_GRAFT_SELECTION"] = Path.GetFullPath(selectionPath);
        string prefetchMode = environment.TryGetValue("MQ_GRAFT_PREFETCH", out string? requestedPrefetch)
            ? requestedPrefetch : "selected";
        if (prefetchMode is not ("selected" or "demand"))
            throw new InvalidDataException("Selected graph benchmark prefetch mode is unsupported.");
        start.Environment["MQ_GRAFT_PREFETCH"] = prefetchMode;
        if (environment.ContainsKey("MQ_PACED_READ_MIB"))
        {
            if (prefetchMode != "demand" || !environment.TryGetValue("LD_PRELOAD", out string? library) ||
                !environment.TryGetValue("MQ_SELECTED_PACER_SHA256", out string? librarySha256) ||
                librarySha256 != await BenchmarkEvidenceService.HashGraphInputAsync(library, ct) ||
                !command.Arguments.Contains("dio", StringComparer.Ordinal))
                throw new InvalidDataException("Paced selected loading requires its interposer and demand direct-I/O contract.");
            string[] files = [Primary, .. donors];
            if (files.Any(path => path.Contains('\n') || path.Contains('\r')))
                throw new InvalidDataException("A selected model path cannot be represented in the pacing file list.");
            string fileList = selectionPath + ".paced-files";
            await using (var list = new FileStream(fileList, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            await using (var writer = new StreamWriter(list))
                foreach (string path in files)
                    await writer.WriteLineAsync(path.AsMemory(), ct);
            start.Environment.Remove("MQ_PACED_READ_FILE");
            start.Environment["MQ_PACED_READ_FILE_LIST"] = Path.GetFullPath(fileList);
        }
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
        var stamped = new HashSet<string>(StringComparer.Ordinal);
        foreach (var directory in _directories)
        {
            if (directory.VerifiedFileStamp == null)
                await VerifyDirectoryAsync(directory, ct);
            else
            {
                await VerifyBackingStampAsync(directory, ct);
                stamped.Add(directory.Location.Path);
            }
        }
        foreach (var range in _ranges)
            if (!stamped.Contains(range.Location.Path))
                await range.Location.CopyVerifiedAsync(Stream.Null, ct);
    }

    private static async Task VerifyBackingStampAsync(BackingDirectory directory, CancellationToken ct)
    {
        if (directory.VerifiedFileStamp != null &&
            await BenchmarkEvidenceService.ReadLinuxFileStampAsync(directory.Location.Path, ct) != directory.VerifiedFileStamp)
            throw new InvalidDataException("A verified selected graph backing changed after preparation.");
    }

    private static async Task VerifyDirectoryAsync(BackingDirectory directory, CancellationToken ct)
    {
        var (location, extent, sha256, _) = directory;
        if (!IsLive(location) || await TensorInventorySourceReader.HashPrefixAsync(location.Path, extent, ct) != sha256 ||
            !IsLive(location))
            throw new InvalidDataException("Selected graph backing directory changed after indexing.");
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
