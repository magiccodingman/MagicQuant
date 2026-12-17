using System.Diagnostics;
using System.Text.Json;
using MagicQuant.Configuration;
using MagicQuant.Models;
using MQ.DB;
using MQ.DB.Models;

namespace MagicQuant.Services;

// Local, read-only neighbourhood of a measured winner. No extra DuckDB
// dimensions, score dispatch, scientific aliases or modifications to the control.
internal static class LocalGraphSubdivision
{
    internal sealed record Proposal(string Recipe, string[] Names, long PayloadDelta,
        long AlignedDelta, string Slice, int FirstLayer, string ProjectedRecipe, long NativeMtpBytes, long MtpAlignedDelta);

    internal static IEnumerable<Proposal> Propose(TensorRecipe parent, TensorRecipe donor,
        Func<string, bool> eligible, int width, int alignment, IReadOnlyDictionary<string, TensorRecipeEntry> nativeMtp)
    {
        if (parent.DirectorySha256 != donor.DirectorySha256 ||
            parent.PrimarySourceSha256 != donor.PrimarySourceSha256 ||
            parent.Entries.Count != donor.Entries.Count || width <= 0 || alignment <= 0)
            throw new InvalidDataException("Local maps require the same source and directory and positive geometry.");
        var alternative = donor.Entries.ToDictionary(x => x.TensorName);
        long Pad(long bytes) => checked((bytes + alignment - 1) / alignment * alignment);
        var changes = new List<(int Layer, string Slice, TensorRecipeEntry Entry)>();
        foreach (var original in parent.Entries)
        {
            string name = original.TensorName;
            if (!alternative.TryGetValue(name, out var next) || original.Shape != next.Shape)
                throw new InvalidDataException("Incompatible local tensor coordinates.");
            var fields = name.Split('.');
            if (fields.Length != 4 || fields[0] != "blk" || fields[3] != "weight" ||
                !int.TryParse(fields[1], out int layer) || layer is < 0 or >= 40 ||
                original == next || original.PayloadSha256 == next.PayloadSha256 || !eligible(name)) continue;
            // Qwen4 block 40 is next-token prediction. Never credit its bytes as trunk savings.
            changes.Add((layer, fields[2], next));
        }
        var mtp = parent.Entries.Where(t => t.TensorName.StartsWith("blk.40.", StringComparison.Ordinal)).ToArray();
        if (mtp.Length == 0 || mtp.Length != nativeMtp.Count ||
            mtp.Any(t => !nativeMtp.TryGetValue(t.TensorName, out var entry) ||
                         entry.TensorName != t.TensorName || entry.Shape != t.Shape))
            throw new InvalidDataException("Missing current Qwen4 MTP coordinates.");
        long mtpDelta = nativeMtp.Values.Sum(t => Pad(t.Length)) - mtp.Sum(t => Pad(t.Length));
        var seen = new HashSet<string> { parent.Sha256, donor.Sha256 };
        foreach (var band in changes.GroupBy(x => (x.Slice, Start: x.Layer / width * width))
                     .OrderBy(g => g.Key.Start).ThenBy(g => g.Key.Slice, StringComparer.Ordinal))
        {
            var replacements = band.ToDictionary(x => x.Entry.TensorName, x => x.Entry);
            var entries = parent.Entries.Select(x => replacements.GetValueOrDefault(x.TensorName, x)).ToArray();
            string id = TensorInventoryStore.IdentifyRecipe(parent.DirectorySha256, entries);
            if (!seen.Add(id)) continue;
            yield return new(id, replacements.Keys.ToArray(),
                entries.Sum(x => x.Length) - parent.Entries.Sum(x => x.Length),
                entries.Sum(x => Pad(x.Length)) - parent.Entries.Sum(x => Pad(x.Length)),
                band.Key.Slice, band.Key.Start, TensorInventoryStore.IdentifyRecipe(parent.DirectorySha256,
                    entries.Select(x => nativeMtp.GetValueOrDefault(x.TensorName, x))),
                nativeMtp.Values.Sum(t => t.Length), mtpDelta);
        }
    }

    internal static async Task ReportAsync(LocalSubdivisionOptions options, PredictionGuidedSelectionResult control,
        CancellationToken ct)
    {
        var watch = Stopwatch.StartNew();
        string directory = Config.Current.Source.TensorInventoryDirectory ??
            throw new InvalidOperationException("Local subdivision requires Tensor Graphing.");
        var store = new TensorInventoryStore(Path.Combine(directory, "tensor-inventory.sqlite"));
        async Task<(TensorRecipe Map, GraphBenchmarkReceipt Receipt)> Resolve(BenchmarkSnapshotRecord row)
        {
            var current = await BenchmarkEvidenceService.ReadCurrentAsync(row.Quant, row.EvidenceIdentityHash, ct)
                ?? throw new InvalidDataException("Local parent or donor no longer has compatible evidence.");
            var receipt = JsonSerializer.Deserialize<GraphBenchmarkReceipt>(await File.ReadAllTextAsync(
                Path.Combine(current.BenchmarkDirectory, GraphBenchmarkReceipt.FileName), ct));
            if (receipt?.Production == null || receipt.Bind(current.Result.Evidence!, "general") != current.Result.Evidence!.SelectedGraph)
                throw new InvalidDataException("Expected an ordinary production graph.");
            return (store.ReadRecipe(receipt.Contract.RecipeSha256)!, receipt);
        }
        var parent = await Resolve(control.UnspacedFrontier.First(x => x.EvidenceIdentityHash == options.ParentEvidence));
        var donor = await Resolve(control.MeasuredSnapshots.First(x => x.EvidenceIdentityHash == options.DonorEvidence));
        var contract = parent.Receipt.Contract;
        if (contract != (donor.Receipt.Contract with { RecipeSha256 = contract.RecipeSha256 }))
            throw new InvalidDataException("Local parent and donor must share an evaluation contract.");
        var baseline = store.FindEvaluations(contract, false).Single(x => x.ObservationId == parent.Receipt.ObservationId);
        string path = new ModelArtifactPathService().GetNativeBaseGgufPath();
        var source = store.ReadVerifiedSource(path, LinuxEvidenceFileStamp.Read(path) ?? "")
            ?? throw new InvalidDataException("Missing verified source directory.");
        if (source.DirectorySha256 != parent.Map.DirectorySha256 ||
            (source.Sha256 != parent.Map.PrimarySourceSha256 && MtpSourceMigration.For(source.Sha256)?.Previous != parent.Map.PrimarySourceSha256))
            throw new InvalidDataException("Local source lineage changed.");
        if (MtpSourceMigration.For(source.Sha256) == null)
            throw new InvalidDataException("Local subdivision currently targets the migrated Qwen4 control.");
        var nativeMtp = source.Tensors.Where(t => t.Name.StartsWith("blk.40.", StringComparison.Ordinal))
            .ToDictionary(t => t.Name, t => new TensorRecipeEntry(t.Name, source.Sha256, t.Type, t.Shape, t.Length, t.Sha256));
        long componentBytes = parent.Map.Entries.Where(t => Config.ExactSourceComponentTensorNames.Contains(t.TensorName)).Sum(t => t.Length);
        var frozen = source.Tensors.Where(t => Config.FreezeFormats.Contains(t.Type) ||
            Config.FreezeTensorNames.Contains(t.Name) || Config.ExactSourceComponentTensorNames.Contains(t.Name))
            .Select(x => x.Name).ToHashSet(StringComparer.Ordinal);
        bool Eligible(string name) => !frozen.Contains(name) &&
            TReg.FindMatchingGroups(name) is [{ Name: var group }] && group == options.Group;
        var rows = new List<object>();
        int flat = 0, reused = 0;
        string stop = "exhausted";
        foreach (var proposal in Propose(parent.Map, donor.Map, Eligible, options.LayersPerBand, parent.Receipt.Layout.Alignment, nativeMtp))
        {
            ct.ThrowIfCancellationRequested();
            var prior = store.FindEvaluations(contract with { RecipeSha256 = proposal.Recipe }, false);
            double? gain = prior.Count == 1 ? baseline.Trace.MeanKld - prior[0].Trace.MeanKld : null;
            if (gain.HasValue) reused++;
            long projectedBytes = parent.Receipt.Layout.SerializedBytes + proposal.AlignedDelta + proposal.MtpAlignedDelta;
            rows.Add(new { proposal, projectedBytes, componentBytes, projectedWithoutComponent = projectedBytes - componentBytes, traceKldGain = gain, observations = prior.Select(x => x.ObservationId).ToArray(),
                disposition = prior.Count switch { 0 => "unmeasured", 1 => "historical-match", _ => "multiple-observations" } });
            flat = gain <= 0 && proposal.AlignedDelta >= 0 ? flat + 1 : 0;
            if (flat >= options.StopAfterFlatBands) { stop = "flat"; break; }
            if (rows.Count >= options.MaxProposals) { stop = "budget"; break; }
        }
        string output = Path.Combine(Cache.OutputDirectory!, "magicquant-manifest",
            $"local-proposals-{DateTime.UtcNow:yyyyMMddTHHmmssfffffffZ}.json");
        await BenchmarkEvidenceService.AtomicWriteAsync(output, new
        {
            options, parent = parent.Map.Sha256, donor = donor.Map.Sha256,
            historicalSource = parent.Map.PrimarySourceSha256, currentSource = source.Sha256,
            rows, stop, reused, wallMs = watch.Elapsed.TotalMilliseconds,
            gpuSeconds = 0, encodedBytes = 0, modelBytesWritten = 0
        }, ct);
        Console.WriteLine($"Local graph proposals ({rows.Count}, {reused} historical matches): {output}");
    }
}
