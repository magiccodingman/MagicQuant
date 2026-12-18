using System.Diagnostics;
using System.Text.Json;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MagicQuant.Runtime;
using MQ.DB;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed class IncrementalSearch(QuantizationService service, IncrementalDiscoveryOptions options)
{
    internal static bool Fits(long bytes, long source, ulong manual) =>
        bytes > 0 && bytes < source && (manual == 0 || (ulong)bytes <= manual);

    internal static bool Material(double gain, long saved, IncrementalDiscoveryOptions options) =>
        double.IsFinite(gain) && ((gain > options.MinimumGain && saved >= 0) ||
            (saved > options.MinimumBytes && gain >= 0));

    internal static IEnumerable<(string Role, string[] Names)> Roles(TensorRecipe parent, TensorRecipe donor,
        IReadOnlySet<string> frozen)
    {
        var alternate = donor.Entries.ToDictionary(e => e.TensorName);
        var roles = new SortedDictionary<string,List<string>>(StringComparer.Ordinal);
        foreach (var e in parent.Entries)
        {
            var name = e.TensorName;
            if (frozen.Contains(name) || !alternate.TryGetValue(name, out var next) ||
                e.Shape != next.Shape || e.PayloadSha256 == next.PayloadSha256) continue;
            var parts = name.Split('.');
            if (parts.Length != 4 || parts[0] != "blk" || parts[3] != "weight" ||
                !int.TryParse(parts[1],out _) || TReg.FindMatchingGroups(name).Length != 1) continue;
            if (!roles.TryGetValue(parts[2], out var group)) roles[parts[2]] = group = [];
            group.Add(name);
        }
        foreach (var (key,names) in roles)
            yield return (key, names.OrderBy(n => int.Parse(n.Split('.')[1])).ToArray());
    }

    internal static (string[],string[]) Split(string[] names, bool parity)
    {
        int half = (names.Length + 1) / 2;
        return parity ? (names.Where((_,i) => i%2==0).ToArray(), names.Where((_,i) => i%2!=0).ToArray())
            : (names[..half], names[half..]);
    }

    private sealed record Point(BenchmarkSnapshotRecord Row, TensorRecipe Recipe, string[] Providers);
    private readonly Dictionary<string,Point> _seen = new(StringComparer.Ordinal);
    private readonly Dictionary<string,Point?> _loaded = new(StringComparer.Ordinal);
    private readonly Dictionary<string,(double Gain,double Error,int Count)> _history = new();
    private readonly List<object> _decisions = [];
    private readonly List<BenchmarkSnapshotRecord> _scores = [];
    private int _fresh;
    private int _duplicates;

    internal async Task<PredictionGuidedSelectionResult> RunAsync(PredictionGuidedSelectionResult control, CancellationToken ct)
    {
        var mtp = InactiveMtp.Current ?? throw new InvalidOperationException("Incremental search requires a reviewed inactive MTP evaluator.");
        string root = Config.Current.Source.TensorInventoryDirectory!;
        var store = new TensorInventoryStore(Path.Combine(root,"tensor-inventory.sqlite"));
        var source = new ModelArtifactPathService().GetNativeBaseGgufPath();
        var indexed = store.ReadVerifiedSource(source, await BenchmarkEvidenceService.ReadLinuxFileStampAsync(source,ct) ?? "")
            ?? throw new InvalidDataException("Incremental source unavailable.");
        if (indexed.Sha256 != mtp.Source) throw new InvalidDataException("Incremental source changed.");
        var original = indexed.Tensors.OrderBy(t => t.Name,StringComparer.Ordinal).Select(t =>
            new TensorRecipeEntry(t.Name,indexed.Sha256,t.Type,t.Shape,t.Length,t.Sha256)).ToArray();
        var native = original.ToDictionary(t => t.TensorName);
        var frozen = original.Where(t => Config.FreezeFormats.Contains(t.Type)).Select(t => t.TensorName)
            .Concat(Config.FreezeTensorNames).Concat(InactiveMtp.Names).Concat(Config.ExactSourceComponentTensorNames)
            .ToHashSet(StringComparer.Ordinal);
        string directory = Path.Combine(Cache.OutputDirectory!, "magicquant-manifest","increments");
        string run = DateTime.UtcNow.ToString("yyyyMMddTHHmmssfffffffZ");
        Directory.CreateDirectory(directory);
        var watch = Stopwatch.StartNew();
        string stage = "A1";
        long component = Config.ExactSourceComponentTensorNames.Sum(n => native[n].Length);
        TensorRecipe Recipe(TensorRecipeEntry[] entries) => new(TensorInventoryStore.IdentifyRecipe(indexed.DirectorySha256,entries),
            indexed.Sha256,indexed.DirectorySha256,entries);
        var nativeMap = Recipe(original);
        var frontier = control.UnspacedFrontier.OrderByDescending(x => x.SizeBytes).ToList();
        var survivors = control.Survivors;
        var removals = control.Eliminations.ToList();
        var anchor = frontier.FirstOrDefault(x => x.Quant.BaseQuant.UniqueId == BaselineQuants.NativeSourceUniqueId)
            ?? throw new InvalidDataException("Missing measured native anchor.");
        var origin = new Point(anchor,nativeMap,[]);
        _seen[nativeMap.Sha256] = origin;
        async Task<Point?> Load(BenchmarkSnapshotRecord row)
        {
            if (row == anchor) return origin;
            if (_loaded.TryGetValue(row.CandidateIdentity,out var retained)) return retained;
            _loaded[row.CandidateIdentity] = null;
            if (row.LocalMap != null) return _seen[row.LocalMap.Recipe];
            var current = await BenchmarkEvidenceService.ReadCurrentAsync(row.Quant,row.EvidenceIdentityHash,ct);
            if (current?.Result.Evidence is not { SelectedGraph: { } graph } ev || ev.EvaluatorHash != mtp.Evaluator) return null;
            var recipe = store.ReadRecipe(graph.RecipeSha256);
            if (recipe == null || recipe.DirectorySha256 != indexed.DirectorySha256 ||
                recipe.Entries.Count != original.Length || recipe.Entries.Any(e => !native.ContainsKey(e.TensorName))) return null;
            var aligned = Recipe(recipe.Entries.Select(e => InactiveMtp.Contains(e.TensorName) ? native[e.TensorName] : e).ToArray());
            var point = new Point(row,aligned,QuantizationService.CompetitiveKeys(row.Quant));
            _seen.TryAdd(aligned.Sha256,point);
            return _loaded[row.CandidateIdentity] = point;
        }

        async Task Save()
        {
            object Row(BenchmarkSnapshotRecord x) => new { x.CandidateIdentity,x.DisplayName,x.Kld,x.Ppl,x.SizeBytes,
                scoredBytes = (long)x.SizeBytes - component - mtp.Bytes, x.EvidenceIdentityHash,
                map = _loaded.GetValueOrDefault(x.CandidateIdentity)?.Recipe.Sha256 ?? x.LocalMap?.Recipe,
                curated = survivors.Contains(x) };
            var caps = new[]{23,22,20,18,16,14,12}.Select(gb => new { gb,
                best = frontier.Where(x => (long)x.SizeBytes - component <= gb * 1_000_000_000L).Min(x => (double?)x.Kld) });
            var matched = control.UnspacedFrontier.Select(x => new { x.Kld,
                saved = (long)x.SizeBytes - frontier.Where(y => y.Kld <= x.Kld).Min(y => (long?)y.SizeBytes) });
            await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(directory,run+"-"+stage+".json"),new
            {
                stage, source = indexed.Sha256, mtp.Evaluator, mtp.Bytes, component, options, _fresh, _duplicates,
                wallSeconds = watch.Elapsed.TotalSeconds, frontier = frontier.Select(Row), caps, matched,
                observations = _scores.Select(Row), decisions = _decisions
            },ct);
        }

        bool Admit()
        {
            if (_fresh >= options.MaxNewRequests) return false;
            _fresh++;
            return true;
        }

        async Task<Point?> Test(Point parent, Point donor, string role, string[] names, double? forecast)
        {
            ct.ThrowIfCancellationRequested();
            if (names.Length == 0) return null;
            var selected = names.ToHashSet(StringComparer.Ordinal);
            var changes = donor.Recipe.Entries.Where(e => selected.Contains(e.TensorName)).ToDictionary(e => e.TensorName);
            var entries = parent.Recipe.Entries.Select(e => changes.GetValueOrDefault(e.TensorName,e)).ToArray();
            var map = Recipe(entries);
            if (_seen.TryGetValue(map.Sha256,out var previous))
            {
                _duplicates++;
                return previous;
            }
            if (entries.Any(e => e.Length > native[e.TensorName].Length || e.Type == native[e.TensorName].Type &&
                e.PayloadSha256 != native[e.TensorName].PayloadSha256)) return null;
            var timer = Stopwatch.StartNew();
            int before = _fresh;
            var row = await service.ScoreLocalMapAsync(parent == origin ? donor.Row : parent.Row,map,
                parent.Providers.Union(donor.Providers).ToArray(),directory,Admit,ct);
            if (row == null)
            {
                _decisions.Add(new { map.Sha256, role, stage, status = _fresh >= options.MaxNewRequests ? "budget" : "ineligible-or-unavailable" });
                return null;
            }
            if (!MeasuredFrontierArchive.HasValidMetrics(row)) throw new InvalidDataException("Invalid local score.");
            var point = new Point(row,map,row.LocalMap!.Providers);
            _seen.Add(map.Sha256,point);
            _scores.Add(row);
            double gain = parent.Row.Kld - row.Kld;
            long saved = (long)parent.Row.SizeBytes - (long)row.SizeBytes;
            var history = _history.GetValueOrDefault(role);
            _history[role] = (history.Gain + gain,history.Error + Math.Abs(gain - (forecast ?? 0)), history.Count + 1);
            var decision = new { stage,role,parent = parent.Recipe.Sha256,donor = donor.Recipe.Sha256,map.Sha256,
                forecast,gain,saved,reused = before == _fresh, elapsedMs = timer.Elapsed.TotalMilliseconds,
                status = Material(gain,saved,options) ? "improvement" : "trade-off-or-flat" };
            _decisions.Add(decision);
            PipelineTrace.Event("discovery.local",decision);
            return point;
        }

        async Task Probe(Point parent, Point donor, string role, string[] names, bool parity, bool recurse)
        {
            var history = _history.GetValueOrDefault(role);
            double? forecast = history.Count == 0 ? null : history.Gain/history.Count;
            var whole = await Test(parent,donor,role,names,forecast);
            if (names.Length < 2 || !recurse || whole == null) return;
            var (a,b) = Split(names,parity);
            foreach (var half in new[]{a,b})
            {
                var result = await Test(parent,donor,role,half,forecast);
                if (result != null && half.Length > 1 && result != whole &&
                    Material(parent.Row.Kld-result.Row.Kld,(long)parent.Row.SizeBytes-(long)result.Row.SizeBytes,options))
                    await Probe(parent,donor,role,half,false,true);
            }
        }

        await Save();
        foreach (var phase in new[]{("A2",options.NativeFidelity),("A3",options.AdaptiveGroups),("A4",options.ExpandedExploration)})
        {
            if (!phase.Item2) continue;
            stage = phase.Item1;
            var seeds = new List<Point>();
            foreach (var row in frontier)
                if (await Load(row) is { } point && point != origin) seeds.Add(point);
            if (stage == "A2")
            {
                foreach (var donor in seeds.GroupBy(x => x.Row.ProviderName).Select(g => g.MinBy(x => x.Row.Kld)!))
                {
                    foreach (var (role,names) in Roles(nativeMap,donor.Recipe,frozen))
                    {
                        await Probe(origin,donor,role,names,false,false);
                        await Probe(donor,origin,role,names,false,false);
                    }
                }
            }
            else
            {
                var pairs = seeds.Zip(seeds.Skip(1)).OrderByDescending(pair => pair.First.Row.SizeBytes-pair.Second.Row.SizeBytes).ToList();
                foreach (var (left,right) in pairs)
                {
                    foreach (var (parent,donor) in new[]{(left,right),(right,left)})
                    {
                        double Priority(string role) => options.RankByEvidence && _history.TryGetValue(role,out var h)
                            ? (h.Gain + h.Error) / h.Count : 0;
                        var roles = Roles(parent.Recipe,donor.Recipe,frozen).OrderByDescending(r => Priority(r.Role)).ToList();
                        if (stage == "A3")
                        {
                            foreach (var (role,names) in roles)
                                await Probe(parent,donor,role,names,false,true);
                        }
                        else
                        {
                            foreach (var (role,names) in roles.Where(r => r.Names.Length > 1 &&
                                (!_history.TryGetValue(r.Role,out var h) || h.Gain+h.Error>0)))
                                await Probe(parent,donor,role,names,true,true);
                            var promising = roles.Where(r => _history.TryGetValue(r.Role,out var h) && h.Gain>0).Take(2).ToArray();
                            if (promising.Length == 2)
                                await Test(parent,donor,"interaction",promising.SelectMany(r => r.Names).ToArray(),
                                    promising.Sum(r => _history[r.Role].Gain/_history[r.Role].Count));
                        }
                    }
                }
            }
            frontier = MeasuredFrontierArchive.Frontier(control.UnspacedFrontier.Concat(_scores)).OrderByDescending(x => x.SizeBytes).ToList();
            survivors = MeasuredSurvivorSpacing.Apply(frontier,removals,new FinalRealBenchmarkEliminationService(),
                Config.SelectionMinimumNeighborGapFractionOfGlobalSpan);
            await Save();
        }
        return new() { Survivors = survivors, UnspacedFrontier = frontier, MeasuredSnapshots = control.MeasuredSnapshots.Concat(_scores).ToArray(),
            Eliminations = removals, ValidationFailures = control.ValidationFailures };
    }
}
