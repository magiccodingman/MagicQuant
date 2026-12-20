using MagicQuant.Models;

namespace MagicQuant.Services;

internal sealed record WriteItem(string Id, string File, string Source, string Action, long? Bytes, bool Estimated = true);

internal static class WritePreview
{
    internal static HashSet<string> Enabled(IEnumerable<FinalSelectionRow> rows) =>
        rows.Where(x => x.Enabled).Select(x => x.Snapshot.CandidateIdentity).ToHashSet(StringComparer.Ordinal);

    internal static bool Approved { get; set; }

    internal static (int Count, long Bytes, int Unknown) Print(string directory, IEnumerable<WriteItem> inputs, TextWriter output)
    {
        string path = Path.GetFullPath(directory);
        output.WriteLine($"Destination {path}");
        var files = new Dictionary<string, WriteItem>(StringComparer.OrdinalIgnoreCase);
        foreach (var x in inputs)
        {
            if (x.Action is "build" or "replace" or "download")
            {
                if (!files.TryAdd(x.File, x) && files[x.File] != x)
                    throw new InvalidDataException($"Conflicting destination {x.File}.");
            }
            string size = x.Bytes is long b ? $"{(x.Estimated ? "~" : "")}{b / 1e9:F4} GB" : "unknown size";
            output.WriteLine($"{x.Id}  {x.Source}  {x.Action}  {x.File}  {size}");
        }
        long bytes = files.Values.Sum(x => x.Bytes ?? 0);
        int unknown = files.Values.Count(x => x.Bytes == null);
        output.WriteLine($"Model writes {files.Count} files, projected {bytes / 1e9:F4} GB plus {unknown} unknown. Shared files counted once. Excludes metadata and scratch.");
        try
        {
            var drive = DriveInfo.GetDrives().Where(d => path.StartsWith(d.Name, StringComparison.Ordinal))
                .MaxBy(d => d.Name.Length);
            if (drive != null) output.WriteLine($"Available {drive.AvailableFreeSpace / 1e9:F2} GB");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { output.WriteLine("Free space unknown."); }
        return (files.Count, bytes, unknown);
    }

    internal static bool Confirm(bool approved, TextReader input, TextWriter output, bool redirected)
    {
        if (approved) return true;
        if (redirected) return false;
        output.Write("Type write to approve, back to edit, or Enter to cancel > ");
        return input.ReadLine()?.Trim() switch { "write" => true, "back" => false, _ => throw new OperationCanceledException("Cancelled before writing.") };
    }

    internal static void Require(string output, IEnumerable<WriteItem> items)
    {
        Print(output, items, Console.Out);
        if (!Confirm(Approved, Console.In, Console.Out, Console.IsInputRedirected))
            throw new OperationCanceledException("No model writes approved. Edit the selection or use --approve-writes for automation.");
    }

    internal static bool Local(BenchmarkSnapshotRecord x) => x.IsHybrid || !x.IsExternalPureBaseline ||
        Config.ExportExternalLearnedBaselines || Config.Current.Discovery.ExcludeExactSourceComponent;
}
