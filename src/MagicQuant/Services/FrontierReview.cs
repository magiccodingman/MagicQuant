namespace MagicQuant.Services;

// Compact defaults change with the budget axis. Explicit edits travel with
// the candidate, including when returning from the write preview.
internal sealed class FrontierReview(SavedRun run, double gap)
{
    private readonly Dictionary<string,bool> edits = new();
    private readonly Choice[] rows = run.Rows.OrderBy(r => r.Kld).ThenBy(r => r.Key, StringComparer.Ordinal).ToArray();
    private string axis = "trunk";
    private bool all;

    internal HashSet<string> Enabled()
    {
        var keys = FrontierCuration.Defaults(FrontierCuration.Axis(rows, axis), axis, gap);
        foreach (var (key, value) in edits)
            if (value) keys.Add(key); else keys.Remove(key);
        return keys;
    }

    internal HashSet<string> Prompt(TextReader input, TextWriter output, string prefix)
    {
        var names = ReleaseNames.ForApproval(run, prefix);
        string? focus = null;
        while (true)
        {
            var front = FrontierCuration.Axis(rows, axis);
            var keys = front.Select(x => x.Key).ToHashSet();
            var compact = FrontierCuration.Defaults(front, axis, gap);
            var enabled = Enabled();
            if (output == Console.Out && !Console.IsOutputRedirected) Console.Clear();
            output.WriteLine($"Final survivor selection | {axis} | compact {compact.Count(enabled.Contains)}/{compact.Count} on / frontier {keys.Count} | {enabled.Count} enabled | {rows.Length} available across both");
            output.WriteLine("GB   trunk = scored payload   main = deployment with MTP and overhead, excluding Engram   * = enabled   + = off-axis");
            output.WriteLine(" ID    Candidate                       Origin         Trunk     MTP    Main   Total       KLD     PPL delta");
            for (int i = 0; i < rows.Length; i++)
            {
                var r = rows[i];
                bool active = enabled.Contains(r.Key);
                if (!(active || compact.Contains(r.Key) || all && keys.Contains(r.Key) || focus == r.Key)) continue;
                var name = names.GetValueOrDefault(r.Key)?.ShortDisplayName ?? r.Label;
                var origin = r.Origin ?? (r.Key.Split(':').Length == 11 ? "increment" : "control");
                double? delta = run.NativePpl > 0 ? (r.Ppl / run.NativePpl - 1) * 100 : null;
                output.WriteLine($"{i+1,3} {(active ? "*" : " ")}{(keys.Contains(r.Key) ? " " : "+")} {name,-31} {origin,-13} {r.Trunk/1e9,6:F2} {r.Mtp/1e9,7:F3} {(r.Bytes-r.Component)/1e9,7:F2} {r.Bytes/1e9,7:F2} {r.Kld,9:F6} {delta,10:+0.000;-0.000;0.000}%");
            }
            if (focus != null) output.WriteLine($"Best fit ID {Array.FindIndex(rows,r => r.Key == focus)+1}");
            output.Write("trunk / main | all / compact | cap GB [main|trunk|total] | toggle ID | ready for preview | cancel > ");
            var command = input.ReadLine()?.Trim() ?? "cancel";
            focus = null;
            switch (command)
            {
                case "cancel": throw new OperationCanceledException();
                case "main": case "trunk": axis = command; break;
                case "all": case "compact": all = command == "all"; break;
                case "ready" when enabled.Count > 0: return enabled;
                default:
                    var parts = command.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length is 2 or 3 && parts[0] == "cap")
                        focus = SizeChoice.Best(rows, parts.ElementAtOrDefault(2) ?? axis, parts[1])?.Key;
                    else if (int.TryParse(command, out int id) && id > 0 && id <= rows.Length)
                    {
                        var key = rows[id-1].Key;
                        edits[key] = !enabled.Contains(key);
                    }
                    break;
            }
        }
    }

    internal async Task ReviewSnapshot(string path, CancellationToken ct)
    {
        while (true)
        {
            var chosen = Prompt(Console.In, Console.Out, Config.OutputNamePrefix);
            Console.WriteLine($"Save {chosen.Count} choices to {path}. No models will be written.");
            Console.Write("Type save to update this selection snapshot only, or Enter to go back > ");
            if (Console.ReadLine() != "save") continue;
            await SelectionArchive.Save(path, run with { Rows = rows.Select(r => r with
                { Curated = chosen.Contains(r.Key), Omission = chosen.Contains(r.Key) ? null : "owner alternative" }).ToArray() }, ct);
            return;
        }
    }
}
