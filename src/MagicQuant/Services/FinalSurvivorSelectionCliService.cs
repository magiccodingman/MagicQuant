using MagicQuant.Models;
using Spectre.Console;

namespace MagicQuant.Services;

public sealed class FinalSurvivorSelectionCliService(ulong displayComponentBytes = 0)
{
    internal static void RequireTerminal(bool recovery, bool redirected)
    {
        if (recovery && redirected)
            throw new InvalidOperationException("Pinned frontier recovery requires interactive approval. Attach a terminal (tmux) and type ready after reviewing the selection.");
    }

    private FrontierReview? review;
    private readonly FinalArtifactNamingService _namingService = new();

    public IReadOnlyList<FinalSelectionRow> Prompt(IReadOnlyCollection<BenchmarkSnapshotRecord> survivors,
        IReadOnlyCollection<BenchmarkSnapshotRecord> pureBaselineSnapshots, BenchmarkSnapshotRecord? pplReference = null,
        bool recovery = false) => PromptSaved(null, survivors, pureBaselineSnapshots, pplReference, recovery);

    internal IReadOnlyList<FinalSelectionRow> PromptSaved(SavedRun? run,
        IReadOnlyCollection<BenchmarkSnapshotRecord> survivors,
        IReadOnlyCollection<BenchmarkSnapshotRecord> pureBaselineSnapshots,
        BenchmarkSnapshotRecord? pplReference = null, bool recovery = false, IReadOnlyList<BenchmarkSnapshotRecord>? alternatives = null, IReadOnlySet<string>? edits = null)
    {
        RequireTerminal(recovery, Console.IsInputRedirected);
        var namingContext = _namingService.CreateContext(pureBaselineSnapshots);
        var reservedFileNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        double? referencePpl = ResolveReferencePpl(pplReference, pureBaselineSnapshots, survivors);

        var names = run == null ? null : ReleaseNames.ForApproval(run, FinalArtifactNamingService.ResolveModelPrefix());
        var enabled = survivors.Select(s=>s.CandidateIdentity).ToHashSet();
        var allowed = run?.Rows.Select(r=>r.Key).ToHashSet();
        var rows = survivors.Concat(alternatives ?? []).DistinctBy(x=>x.CandidateIdentity)
            .Where(x=>allowed==null || allowed.Contains(x.CandidateIdentity))
            .Where(x => !x.IsNativeReference)
            .OrderByDescending(x=>enabled.Contains(x.CandidateIdentity))
            .ThenBy(x => x.Kld)
            .ThenBy(x => x.SizeBytes)
            .Select((snapshot, index) =>
            {
                var name = names?.GetValueOrDefault(snapshot.CandidateIdentity)
                    ?? _namingService.BuildName(snapshot, namingContext, reservedFileNames);
                return new FinalSelectionRow
                {
                    Id = index + 1,
                    Enabled = (edits ?? enabled).Contains(snapshot.CandidateIdentity),
                    Snapshot = snapshot,
                    PlannedFileName = name.FileName,
                    // Show the same normalized public short label used by README/manifest tables.
                    // The full GGUF filename remains PlannedFileName.
                    PlannedDisplayName = string.IsNullOrWhiteSpace(name.ShortDisplayName) ? name.DisplayName : name.ShortDisplayName,
                    PlannedProviderName = ResolveProviderName(snapshot, name),
                    PlannedQuantFamily = name.QuantFamilyOrBaseline
                };
            })
            .ToList();

        if (rows.Count == 0)
        {
            AnsiConsole.MarkupLine("[yellow]No survivors remained after brutal real-truth elimination.[/]");
            return rows;
        }

        if (Console.IsInputRedirected)
        {
            AnsiConsole.MarkupLine("[grey]Default survivor selection. Writing requires --approve-writes.[/]");
            return rows;
        }

        if (run != null && InactiveMtp.Carrier != null && run.Rows.All(r => r.Trunk > 0 && r.Bytes > r.Component && r.Kld != null))
        {
            review ??= new FrontierReview(run, Config.SelectionMinimumNeighborGapFractionOfGlobalSpan);
            MagicQuant.Runtime.PipelineTrace.Event("brrr.owner-review-ready", new { candidates = rows.Count });
            var chosen = review.Prompt(Console.In, Console.Out, FinalArtifactNamingService.ResolveModelPrefix());
            foreach (var row in rows) row.Enabled = chosen.Contains(row.Snapshot.CandidateIdentity);
            MagicQuant.Runtime.PipelineTrace.Event("brrr.owner-review-released", new { candidates = rows.Count });
            return rows;
        }

        bool firstRender = true, all = false;
        string? focus=null;
        var facts=run?.Rows.ToDictionary(r=>r.Key);
        while (true)
        {
            var visible=rows.Where(r=>all || r.Enabled || enabled.Contains(r.Snapshot.CandidateIdentity) ||
                r.Snapshot.CandidateIdentity==focus).ToList();
            Render(visible, referencePpl, facts);
            AnsiConsole.WriteLine("all / compact | cap 27 [main|trunk|total] in decimal GB. Main includes MTP and headers, excludes Engram. Toggle an alternative by ID or retain its recipe in publication.");
            if (focus!=null) AnsiConsole.WriteLine($"Best fitting row {rows.Single(r=>r.Snapshot.CandidateIdentity==focus).Id}");
            if (firstRender)
            {
                MagicQuant.Runtime.PipelineTrace.Event("brrr.owner-review-ready", new { candidates = rows.Count });
                firstRender = false;
            }

            string input = AnsiConsole.Prompt(
                    new TextPrompt<string>("Toggle [cyan]row number[/], type [green]ready[/] for write preview, or cancel to keep only the snapshot")
                        .AllowEmpty())
                .Trim();

            if (input is "all" or "compact") { all=input=="all";focus=null;continue; }
            if(input.StartsWith("cap ") && run!=null)
            {
                var parts=input.Split(' ',StringSplitOptions.RemoveEmptyEntries);
                focus=parts.Length is 2 or 3 ? SizeChoice.Best(run.Rows,parts.ElementAtOrDefault(2)??"main",parts[1])?.Key : null;
                if(focus==null) { AnsiConsole.WriteLine("No matching measured row. Press Enter."); Console.ReadLine(); }
                continue;
            }
            if (input.Equals("cancel", StringComparison.OrdinalIgnoreCase)) throw new OperationCanceledException();
            if ((!recovery && string.IsNullOrWhiteSpace(input)) ||
                string.Equals(input, "ready", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(input, "continue", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(input, "done", StringComparison.OrdinalIgnoreCase))
            {
                if (rows.Any(x => x.Enabled))
                {
                    MagicQuant.Runtime.PipelineTrace.Event("brrr.owner-review-released", new { candidates = rows.Count });
                    return rows;
                }

                AnsiConsole.MarkupLine("[red]At least one survivor must remain enabled.[/]");
                continue;
            }

            if (!int.TryParse(input, out var id))
            {
                AnsiConsole.MarkupLine($"[yellow]Unknown selection command:[/] {Markup.Escape(input)}");
                continue;
            }

            var row = rows.FirstOrDefault(x => x.Id == id);
            if (row == null)
            {
                AnsiConsole.MarkupLine($"[yellow]No row exists with ID {id}.[/]");
                continue;
            }

            row.Enabled = !row.Enabled;
        }
    }

    internal static bool ShowEngram(ulong bytes, IEnumerable<string> names) =>
        bytes > 0 && ArtifactSizeDisplay.IsEngramComponent(names);

    private void Render(IReadOnlyCollection<FinalSelectionRow> rows, double? referencePpl, Dictionary<string,Choice>? facts)
    {
        AnsiConsole.Clear();
        AnsiConsole.Write(new Rule("[yellow]Final Survivor Selection[/]") { Justification = Justify.Left });

        var table = new Table().Border(TableBorder.Rounded).Expand();
        table.AddColumn("ID");
        table.AddColumn("State");
        table.AddColumn("Display / Model");
        table.AddColumn("Provider");
        table.AddColumn("Quant Family");
        table.AddColumn("KLD");
        table.AddColumn("PPL Δ %");
        bool showEngram = ShowEngram(displayComponentBytes, Config.ExactSourceComponentTensorNames);
        ulong mtp = showEngram ? (ulong)(InactiveMtp.Current?.Bytes ?? 0) : 0;
        bool variable = showEngram && facts?.Values.Any(r=>r.Mtp>0)==true;
        if (mtp > 0 || variable)
        {
            table.AddColumn("Scored trunk*");
            table.AddColumn("MTP");
            table.AddColumn("Engram");
        }
        if (showEngram)
            table.AddColumn(mtp > 0 || variable ? "With MTP*" : "GPU size (GB)*");
        table.AddColumn(showEngram ? "Total (GB)" : "Size (GB)");

        foreach (var row in rows)
        {
            var snap = row.Snapshot;
            string state = row.Enabled ? "[green]ENABLED[/]" : "[red]DISABLED[/]";
            string displayValue = string.IsNullOrWhiteSpace(row.PlannedDisplayName) ? snap.DisplayName : row.PlannedDisplayName;
            string providerValue = string.IsNullOrWhiteSpace(row.PlannedProviderName) ? snap.ProviderName : row.PlannedProviderName;
            string familyValue = string.IsNullOrWhiteSpace(row.PlannedQuantFamily) ? snap.BaselineFamily : row.PlannedQuantFamily;

            string display = row.Enabled ? Markup.Escape(displayValue) : $"[grey]{Markup.Escape(displayValue)}[/]";
            string provider = row.Enabled ? Markup.Escape(providerValue) : $"[grey]{Markup.Escape(providerValue)}[/]";
            string family = row.Enabled ? Markup.Escape(familyValue) : $"[grey]{Markup.Escape(familyValue)}[/]";
            string kld = row.Enabled ? $"[cyan]{snap.Kld:0.000000}[/]" : $"[grey]{snap.Kld:0.000000}[/]";
            string pplDelta = FormatPplDeltaPercent(snap.Ppl, referencePpl);
            string ppl = row.Enabled ? $"[cyan]{pplDelta}[/]" : $"[grey]{pplDelta}[/]";
            string SizeCell(string value) => row.Enabled ? $"[cyan]{value}[/]" : $"[grey]{value}[/]";
            var cells = new List<string> { row.Id.ToString(), state, display, provider, family, kld, ppl };
            var fact=facts?.GetValueOrDefault(snap.CandidateIdentity);
            if(fact?.Omission!=null) cells[1]+=" ("+fact.Omission+")";
            if(variable)
            {
                cells.Add(SizeCell(fact?.Trunk is long bytes ? ArtifactSizeDisplay.ToGB((ulong)bytes) : "?"));
                cells.Add(SizeCell(fact?.Mtp is long extra ? ArtifactSizeDisplay.ToGB((ulong)extra) : "?"));
                cells.Add(SizeCell(ArtifactSizeDisplay.ToGB(displayComponentBytes)));
            }
            else if (mtp > 0)
            {
                cells.Add(SizeCell(ArtifactSizeDisplay.ExcludingComponent(snap.SizeBytes, displayComponentBytes + mtp)));
                cells.Add(SizeCell(ArtifactSizeDisplay.ToGB(mtp)));
                cells.Add(SizeCell(ArtifactSizeDisplay.ToGB(displayComponentBytes)));
            }
            if (showEngram)
                cells.Add(SizeCell(ArtifactSizeDisplay.ExcludingComponent(snap.SizeBytes, displayComponentBytes)));
            cells.Add(SizeCell(ArtifactSizeDisplay.ToGB(snap.SizeBytes)));
            table.AddRow(cells.ToArray());
        }

        AnsiConsole.Write(table);
        if (variable) AnsiConsole.WriteLine("* Scored tensor payload excludes MTP, Engram and headers. With MTP includes headers. Neither is VRAM.");
        else if (mtp > 0)
            AnsiConsole.WriteLine("* Projected GB including GGUF overhead. With MTP excludes Engram. Runtime VRAM depends on placement and buffers.");
        else if (showEngram)
            AnsiConsole.MarkupLine($"[grey]* GPU size excludes {ArtifactSizeDisplay.ToGB(displayComponentBytes)} GB of Engram (N-gram table and companions). Actual VRAM depends on offload, KV cache and buffers.[/]");
        AnsiConsole.MarkupLine("[grey]PPL Δ % is measured against the native/reference PPL when available. Negative is better; larger positive values are worse.[/]");
    }

    private static string ResolveProviderName(BenchmarkSnapshotRecord snapshot, FinalArtifactName name)
    {
        if (name.ProviderToken == "Native") return "NVIDIA";
        if (snapshot.IsHybrid)
            return "MagicQuant";

        // MQ-* in the planned artifact name can mean "rebuilt by MagicQuant".
        // It must not overwrite the semantic upstream provider for rebuilt Unsloth/custom baselines.
        return HybridBenchmarkRepository.ResolveProviderName(snapshot.Quant, exportNaming: false);
    }

    private static double? ResolveReferencePpl(
        BenchmarkSnapshotRecord? pplReference,
        IReadOnlyCollection<BenchmarkSnapshotRecord> pureBaselineSnapshots,
        IReadOnlyCollection<BenchmarkSnapshotRecord> survivors)
    {
        if (pplReference is { Ppl: > 0d })
            return pplReference.Ppl;

        var bestPure = pureBaselineSnapshots
            .Where(x => x.Ppl > 0d)
            .OrderBy(x => x.Kld)
            .ThenByDescending(x => x.SizeBytes)
            .FirstOrDefault();

        if (bestPure != null)
            return bestPure.Ppl;

        return survivors
            .Where(x => x.Ppl > 0d)
            .OrderBy(x => x.Kld)
            .FirstOrDefault()
            ?.Ppl;
    }

    private static string FormatPplDeltaPercent(double ppl, double? referencePpl)
    {
        if (referencePpl is null or <= 0d || ppl <= 0d)
            return "n/a";

        double delta = ((ppl - referencePpl.Value) / referencePpl.Value) * 100d;
        return $"{delta:0.000}%";
    }
}