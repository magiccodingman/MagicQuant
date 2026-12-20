using MQ.DB;
using System.Diagnostics;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed class CarrierSearch(QuantizationService service, IncrementalDiscoveryOptions options)
{
    internal sealed record Point(BenchmarkSnapshotRecord Row, TensorRecipe Map, long Scored, long Mtp, string Trunk);
    internal sealed record Patch(string Role, Point Donor, int[] Slots, long Delta, double Loss, int Witnesses);
    internal sealed record Proposal(Point Parent, TensorRecipe Map, string Stage, Patch[] Edits, long Bytes, double Prediction, double Gain);
    internal static TensorRecipe Edit(TensorRecipe parent, params Patch[] patches)
    {
        var entries = parent.Entries.ToArray();
        var changed = new HashSet<int>();
        foreach (var patch in patches)
            foreach (int i in patch.Slots)
            {
                var next = patch.Donor.Map.Entries[i];
                if (!changed.Add(i) || entries[i].TensorName != next.TensorName ||
                    entries[i].Shape != next.Shape) throw new InvalidDataException("Overlapping or incompatible carrier edit.");
                entries[i] = next;
            }
        return parent with { Entries = entries, Sha256 = TensorInventoryStore.IdentifyRecipe(parent.DirectorySha256, entries) };
    }

    internal static int[] Late(int[] slots, TensorRecipe recipe)
    {
        int Layer(int i) => int.Parse(recipe.Entries[i].TensorName.Split('.')[1]);
        var levels = slots.Select(Layer).Distinct().OrderDescending().ToArray();
        return slots.Where(i => levels.Take((levels.Length + 4) / 5).Contains(Layer(i))).ToArray();
    }

    internal static string Group(string name)
    {
        if (name.Contains(".ple_", StringComparison.Ordinal)) return "ple";
        if (name.EndsWith(".ffn_up_exps.weight") || name.EndsWith(".ffn_gate_exps.weight")) return "routed";
        if (name.EndsWith(".ffn_down_exps.weight")) return "routed-down";
        var matches = TReg.FindMatchingGroups(name);
        return matches.Length == 1 ? matches[0].Name : "";
    }

    // Compare changes on a matched residual carrier, falling back to a local size slope.
    internal static (double Loss, int Count) Forecast(Point parent, Point donor, int[] mask,
        IReadOnlyList<Point> evidence, long delta)
    {
        bool Matches(Point x, Point target) => mask.All(i => x.Map.Entries[i].PayloadSha256 == target.Map.Entries[i].PayloadSha256);
        var left = evidence.Where(x => Matches(x, parent)).ToArray();
        var right = evidence.Where(x => Matches(x, donor)).ToArray();
        var slots = mask.ToHashSet();
        var samples = new List<double>();
        foreach (var a in left)
            foreach (var b in right)
            {
                if (b.Scored - a.Scored != delta) continue;
                if (Enumerable.Range(0, a.Map.Entries.Count).All(i => slots.Contains(i) ||
                    a.Map.Entries[i].PayloadSha256 == b.Map.Entries[i].PayloadSha256))
                    samples.Add(b.Row.Kld - a.Row.Kld);
            }
        if (samples.Count > 0) return (samples.Order().ElementAt(samples.Count / 2), samples.Count);
        var near = evidence.Where(x => x.Scored != parent.Scored && Math.Sign(x.Scored - parent.Scored) == Math.Sign(delta))
            .OrderBy(x => Math.Abs(x.Scored - parent.Scored - delta)).Take(3).ToArray();
        return (near.Length == 0 ? 0 : near.Average(x => Math.Clamp(delta / (double)(x.Scored - parent.Scored), 0, 1) * (x.Row.Kld - parent.Row.Kld)), 0);
    }

    internal static double? Best(IEnumerable<Point> rows, long cap) => rows.Where(x => x.Scored <= cap).Min(x => (double?)x.Row.Kld);

    private List<Proposal> Plan(List<Point> evidence, Point native, HashSet<string> frozen)
    {
        var inputs = evidence.Where(x => !x.Row.IsHybrid && !x.Row.IsNativeReference).DistinctBy(x => x.Trunk).ToArray();
        var roles = native.Map.Entries.Select((t, i) => (t.TensorName, i)).Where(x => !frozen.Contains(x.TensorName))
            .GroupBy(x => Group(x.TensorName)).ToDictionary(g => g.Key, g => g.Select(x => x.i).ToArray());
        int[] Mask(params string[] groups) => groups.SelectMany(g => roles.GetValueOrDefault(g) ?? []).ToArray();
        var routed = Mask("routed");
        var masks = new Dictionary<string, int[]>
        {
            ["up-gate"] = Mask("ffn_up_gate", "routed"),
            ["down"] = Mask("ffn_down", "routed-down"),
            ["routed"] = routed,
            ["late"] = Late(routed, native.Map),
            ["ple"] = Mask("ple"),
            ["kv"] = Mask("attn_kv"),
            ["embedding"] = Mask("embeddings"),
            ["router"] = Mask("moe_router")
        };
        var all = new List<Proposal>();
        var known = evidence.Select(p => p.Trunk).ToHashSet();
        var winners = inputs.Where(p => Best(inputs, p.Scored) >= p.Row.Kld).ToArray();
        foreach (var parent in winners)
        {
            var donors = inputs.Where(d => d != parent).OrderBy(d => Math.Abs(d.Scored - parent.Scored))
                .GroupBy(d => (d.Row.ProviderName, smaller: d.Scored < parent.Scored))
                .SelectMany(g => g.Take(2)).ToArray();
            var patches = new List<Patch>();
            void Offer(string stage, params Patch[] edits)
            {
                long bytes = parent.Scored + edits.Sum(e => e.Delta);
                double estimate = Math.Max(0, parent.Row.Kld + edits.Sum(e => e.Loss));
                if (bytes <= 0 || bytes >= native.Scored || edits.Sum(e => e.Delta) >= 0 && estimate >= parent.Row.Kld) return;
                double gain = (Best(evidence, bytes) ?? parent.Row.Kld) - estimate;
                var map = Edit(parent.Map, edits);
                if (!known.Add(TrunkId(map))) { suppressed++; return; }
                all.Add(new(parent, map, stage, edits, bytes, estimate, gain));
            }
            foreach (var (role, mask) in masks.Where(x => x.Value.Length > 0))
            {
                var emitted = new HashSet<string>();
                foreach (var donor in donors.Append(native))
                {
                    bool restore = donor == native;
                    if (restore && (!options.NativeFidelity || role is not ("ple" or "embedding" or "kv"))) continue;
                    int[] change = mask.Where(i => parent.Map.Entries[i].PayloadSha256 != donor.Map.Entries[i].PayloadSha256).ToArray();
                    if (change.Length == 0 || change.Any(i => parent.Map.Entries[i].Shape != donor.Map.Entries[i].Shape) ||
                        !emitted.Add(string.Join("", mask.Select(i => donor.Map.Entries[i].PayloadSha256)))) continue;
                    long delta = change.Sum(i => donor.Map.Entries[i].Length - parent.Map.Entries[i].Length);
                    var (loss, count) = Forecast(parent, donor, change, evidence, delta);
                    var patch = new Patch(role, donor, change, delta, loss, count);
                    if (!restore) patches.Add(patch);
                    if (restore || options.AdaptiveGroups) Offer(restore ? "A2" : "A3", patch);
                }
            }
            if (!options.ExpandedExploration) continue;
            foreach (var up in patches.Where(p => p.Role == "up-gate"))
            {
                foreach (var down in patches.Where(p => p.Role == "down" && p.Donor != up.Donor)
                    .OrderByDescending(p => p.Witnesses > 0).ThenBy(p => Math.Abs(p.Delta + up.Delta)).Take(2))
                    Offer("A4", up, down);
            }
            foreach (var saving in patches.Where(p => p.Delta < 0).OrderBy(p => p.Loss / -p.Delta).Take(3))
            {
                var upgrade = patches.Where(p => p.Delta > 0 && p.Delta <= -saving.Delta && p.Loss < 0 &&
                    !saving.Slots.Intersect(p.Slots).Any()).MinBy(p => p.Loss);
                if (upgrade != null) Offer("A4", saving, upgrade);
            }
        }
        // One strongest lead per stage, edit family and scored-size interval.
        return all.OrderByDescending(p => p.Gain).ThenByDescending(p => p.Edits.Sum(x => x.Witnesses))
            .ThenBy(p => p.Map.Sha256, StringComparer.Ordinal)
            .DistinctBy(p => (p.Stage, p.Edits[0].Role, Band: p.Bytes / 4_000_000_000L)).ToList();
    }

    private int suppressed;
    private HashSet<string> omitted = [];
    private string TrunkId(TensorRecipe map) => TensorInventoryStore.IdentifyRecipe(map.DirectorySha256,
        map.Entries.Where(t => !omitted.Contains(t.TensorName)));

    internal async Task<PredictionGuidedSelectionResult> RunAsync(PredictionGuidedSelectionResult control, CancellationToken ct)
    {
        var ctx = InactiveMtp.Carrier ?? throw new InvalidOperationException("Parent-relative discovery needs a verified graph source and compatible evaluator.");
        var store = new TensorInventoryStore(Path.Combine(Config.Current.Source.TensorInventoryDirectory!, "tensor-inventory.sqlite"));
        var indexed = ctx.Indexed;
        omitted = ctx.Native.Keys.Concat(Config.ExactSourceComponentTensorNames).ToHashSet();
        var frozen = omitted.Concat(Config.FreezeTensorNames).Concat(indexed.Tensors.Where(t => Config.FreezeFormats.Contains(t.Type)).Select(t => t.Name)).ToHashSet();
        var original = indexed.Tensors.OrderBy(t => t.Name, StringComparer.Ordinal).Select(t =>
            new TensorRecipeEntry(t.Name, indexed.Sha256, t.Type, t.Shape, t.Length, t.Sha256)).ToArray();
        var source = new TensorRecipe(TensorInventoryStore.IdentifyRecipe(indexed.DirectorySha256, original), indexed.Sha256, indexed.DirectorySha256, original);
        var price = new MeasuredDiscoveryFootprints(new DiscoveryResourceObjective(DiscoveryResourceAxis.SerializedBytes));
        Point Describe(BenchmarkSnapshotRecord row, TensorRecipe map)
        {
            long mtp = map.Entries.Where(t => ctx.Native.ContainsKey(t.TensorName)).Sum(t => t.Length);
            long scored = map.Entries.Where(t => !omitted.Contains(t.TensorName)).Sum(t => t.Length);
            price.Register(row.EvidenceIdentityHash!, checked((long)row.SizeBytes), scored);
            return new(row, map, scored, mtp, TrunkId(map));
        }
        var observations = new List<Point>();
        var maps = new Dictionary<string, TensorRecipe>();
        foreach (var row in control.MeasuredSnapshots)
        {
            ct.ThrowIfCancellationRequested();
            if (row.IsNativeReference) { observations.Add(Describe(row, source)); continue; }
            if (!ctx.Recipes.TryGetValue(row.EvidenceIdentityHash ?? "", out var sha)) continue;
            if (!maps.TryGetValue(sha, out var map))
            {
                map = store.ReadRecipe(sha);
                if (map == null || map.PrimarySourceSha256 != ctx.Source || map.DirectorySha256 != source.DirectorySha256 ||
                    map.Entries.Count != original.Length || map.Entries.Where((t, i) => t.TensorName != original[i].TensorName ||
                    (frozen.Contains(t.TensorName) && !ctx.Native.ContainsKey(t.TensorName) && t.PayloadSha256 != original[i].PayloadSha256) ||
                    OneBitSearch.Disabled && OneBitSearch.IsFormat(t.Type)).Any()) continue;
                maps.Add(sha, map);
            }
            observations.Add(Describe(row, map));
        }
        if (observations.Count != control.MeasuredSnapshots.Count)
            throw new InvalidDataException($"Recovered {observations.Count}/{control.MeasuredSnapshots.Count} compatible carrier maps. Preserving historical selection.");
        var native = observations.Single(x => x.Row.IsNativeReference);
        var evidence = observations.DistinctBy(p => p.Map.Sha256).ToList();
        var start = Stopwatch.StartNew();
        var phaseWatch = Stopwatch.StartNew();
        var folder = Path.Combine(Cache.OutputDirectory!, "magicquant-manifest", "increments");
        Directory.CreateDirectory(folder);
        string run = DateTime.UtcNow.ToString("yyyyMMddTHHmmssfffffffZ");
        var proposals = Plan(evidence, native, frozen);
        var ranks = proposals.Select((p, i) => new
        {
            rank = i + 1,
            p.Stage,
            map = p.Map.Sha256,
            parent = p.Parent.Map.Sha256,
            p.Prediction,
            p.Bytes,
            p.Gain,
            edits = p.Edits.Select(e => new { e.Role, donor = e.Donor.Map.Sha256, e.Loss, e.Witnesses, names = e.Slots.Select(i => p.Map.Entries[i].TensorName) })
        }).ToArray();
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(folder, run + "-blind.json"),
            new { source = ctx.Source, ctx.Evaluator, calibration = Cache.ActiveImatrixIdentityHash, options, suppressed, ranks }, ct);
        Console.WriteLine($"Carrier discovery: {evidence.Count} maps, {proposals.Count} blind proposals frozen. A2 native={options.NativeFidelity}, A3 adaptive={options.AdaptiveGroups}, A4 complementary={options.ExpandedExploration}.");
        var held = await CarrierReceipts.Read(options.ReuseObservations, ctx.Source, ct);
        CarrierReceipts.Bind(held);
        var reports = new List<object>();
        var additions = new List<Point>();
        var seen = evidence.Select(x => x.Trunk).ToHashSet();
        var known = held.Select(h => h.Map.Sha256).ToHashSet();
        int fresh = 0, duplicates = 0;
        var catalog = evidence.ToDictionary(x => x.Map.Sha256);
        List<Point> Current() => evidence.Concat(additions).ToList();
        object Row(Point p) => new
        {
            p.Row.CandidateIdentity,
            p.Row.DisplayName,
            p.Row.ProviderName,
            p.Row.SizeBytes,
            p.Row.Kld,
            p.Row.Ppl,
            p.Row.EvidenceIdentityHash,
            map = p.Map.Sha256,
            p.Scored,
            p.Mtp,
            p.Trunk
        };
        var removals = new List<BaselineEliminationRecord>();
        IReadOnlyList<BenchmarkSnapshotRecord> frontier = [];
        IReadOnlyList<BenchmarkSnapshotRecord> curated = [];
        IReadOnlyList<BenchmarkSnapshotRecord> deployment = [];
        IReadOnlyList<BenchmarkSnapshotRecord> alternatives = [];
        async Task Save(string stage)
        {
            var rows = Current();
            var byId = rows.ToDictionary(p => p.Row.CandidateIdentity);
            BenchmarkSnapshotRecord[] Axis(Func<Point,ulong> size) =>
                FrontierCuration.Pareto(rows, size, p => p.Row.Kld, p => p.Row.CandidateIdentity)
                    .Select(p => p.Row).ToArray();
            frontier = Axis(p => checked((ulong)p.Scored));
            deployment = Axis(p => checked(p.Row.SizeBytes - (ulong)ctx.ComponentBytes));
            // Native stays in both research ledgers. It cannot eliminate or occupy
            // an endpoint in either publication view.
            var eligible = rows.Where(p => !p.Row.IsNativeReference).ToArray();
            var trunk = FrontierCuration.Pareto(eligible, p => (ulong)p.Scored, p => p.Row.Kld, p => p.Row.CandidateIdentity);
            var main = FrontierCuration.Pareto(eligible, p => p.Row.SizeBytes - (ulong)ctx.ComponentBytes, p => p.Row.Kld, p => p.Row.CandidateIdentity);
            alternatives = trunk.Concat(main).Select(p => p.Row).DistinctBy(x => x.CandidateIdentity).ToArray();
            removals = [];
            curated = MeasuredSurvivorSpacing.Apply(trunk.Select(p => p.Row).ToArray(), removals, new FinalRealBenchmarkEliminationService(),
                Config.SelectionMinimumNeighborGapFractionOfGlobalSpan, price);
            var caps = Enumerable.Range(1, (int)(native.Scored / 1e9)).Select(gb =>
            {
                long bytes = gb * 1_000_000_000L;
                double? before = Best(evidence, bytes), after = Best(rows, bytes);
                var oldMain = evidence.Where(p => (long)p.Row.SizeBytes - ctx.ComponentBytes <= bytes).Min(p => (double?)p.Row.Kld);
                var newMain = rows.Where(p => (long)p.Row.SizeBytes - ctx.ComponentBytes <= bytes).Min(p => (double?)p.Row.Kld);
                return new { gb, before, after, oldMain, newMain, gainPerSecond = (before - after) / Math.Max(0.001, start.Elapsed.TotalSeconds) };
            });
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(folder, run + "-" + stage + ".json"), new
            {
                stage,
                ctx.Source,
                calibration = Cache.ActiveImatrixIdentityHash,
                ctx.ComponentBytes,
                ctx.Evaluator,
                stageSeconds = phaseWatch.Elapsed.TotalSeconds,
                wallSeconds = start.Elapsed.TotalSeconds,
                fresh,
                duplicates,
                caps,
                recall = held.Count(h => proposals.Any(p => p.Map.Sha256 == h.Map.Sha256)),
                held = held.Count,
                before = control.Survivors.Select(r => r.CandidateIdentity),
                frontier = frontier.Select(x => Row(byId[x.CandidateIdentity])),
                deployment = deployment.Select(x => Row(byId[x.CandidateIdentity])),
                curated = curated.Select(x => x.CandidateIdentity),
                reports,
                additions = additions.Select(Row)
            }, ct);
        }
        async Task Score(string stage, Point parent, TensorRecipe map, string[] providers, string donor, double? forecast, bool reuseOnly)
        {
            ct.ThrowIfCancellationRequested();
            string trunk = TrunkId(map);
            if (seen.Contains(trunk)) { duplicates++; return; }
            var diff = map.Entries.Where((e, i) => e.PayloadSha256 != parent.Map.Entries[i].PayloadSha256).Select(e => e.TensorName).ToArray();
            var timer = Stopwatch.StartNew();
            bool measured = false;
            bool Admit()
            {
                if (reuseOnly || fresh >= options.MaxNewRequests) return false;
                fresh++; measured = true; return true;
            }
            var row = await service.ScoreLocalMapAsync(parent.Row, map, parent.Map, providers,
                new MapLineage(parent.Map.Sha256, parent.Row.EvidenceIdentityHash, donor, null, diff, providers), Admit, ct);
            if (row == null) { reports.Add(new { stage, map.Sha256, status = "ineligible-or-not-admitted" }); return; }
            var point = Describe(row, map);
            double? gain = Best(Current(), point.Scored) - row.Kld;
            additions.Add(point); seen.Add(trunk);
            reports.Add(new
            {
                stage,
                map.Sha256,
                measured,
                forecast,
                rank = Array.FindIndex(ranks, x => x.map == map.Sha256) + 1,
                error = forecast - row.Kld,
                gain,
                seconds = timer.Elapsed.TotalSeconds,
                gainPerSecond = gain / Math.Max(timer.Elapsed.TotalSeconds, 0.001),
                row.LocalMap?.SelectedProcessWallMs
            });
            Console.WriteLine($"{stage} {map.Sha256[..12]} {(measured ? "measured" : "reused")} KLD {row.Kld:F6}, scored {point.Scored / 1e9:F3} GB, {timer.Elapsed.TotalSeconds:F1}s");
        }
        try
        {
            await Save("A1");
            phaseWatch.Restart();
            foreach (var h in held)
            {
                if (!catalog.TryGetValue(h.Parent, out var parent)) throw new InvalidDataException("No matching historical carrier for " + h.Label);
                var donors = observations.Where(p => !p.Row.IsHybrid && h.Donors!.Contains(p.Row.Config.BaseQuant)).ToArray();
                if (h.Map.Entries.Count != original.Length || h.Map.DirectorySha256 != indexed.DirectorySha256 ||
                    h.Map.Entries.Where((e, i) => e.TensorName != original[i].TensorName ||
                    e.PayloadSha256 != parent.Map.Entries[i].PayloadSha256 &&
                    (frozen.Contains(e.TensorName) || !donors.Any(d => d.Map.Entries[i].PayloadSha256 == e.PayloadSha256))).Any())
                    throw new InvalidDataException($"Unmatched carrier or donor evidence for {h.Label}.");
                var prov = donors.Select(d => d.Row.ProviderName).Append(parent.Row.ProviderName).Distinct().ToArray();
                await Score("held-" + h.Label, parent, h.Map, prov, string.Join("+", donors.Select(x => x.Map.Sha256)), proposals.FirstOrDefault(x => x.Map.Sha256 == h.Map.Sha256)?.Prediction, true);
            }
            await Save("held");
            foreach (string phase in new[] { "A2", "A3", "A4" })
            {
                phaseWatch.Restart();
                var batch = proposals.Where(p => p.Stage == phase && !known.Contains(p.Map.Sha256)).ToArray();
                Console.WriteLine($"{phase} {batch.Length} independent proposals after retained matches.");
                if (batch.Length == 0) await Save(phase);
                foreach (var p in batch)
                {
                    var providers = p.Edits.Select(x => x.Donor.Row.ProviderName).Append(p.Parent.Row.ProviderName).Distinct().ToArray();
                    await Score(phase, p.Parent, p.Map, providers, string.Join("+", p.Edits.Select(e => e.Donor.Map.Sha256)), p.Prediction, false);
                    await Save(phase);
                }
            }
            await Save("combined");
            return new()
            {
                MeasuredSnapshots = control.MeasuredSnapshots.Concat(additions.Select(x => x.Row)).ToArray(),
                Survivors = curated,
                UnspacedFrontier = alternatives,
                Eliminations = removals,
                ValidationFailures = control.ValidationFailures
            };
        }
        finally { CarrierReceipts.Clear(); }
    }
}
