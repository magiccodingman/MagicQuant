using System.Text.Json;
using MagicQuant.Models;
using MQ.DB;
using MQ.DB.Models;

namespace MagicQuant.Services;

internal sealed record MapLineage(string Parent, string? ParentEvidence, string Donor, string? DonorEvidence,
    string[] TensorsFromDonor, string[] DonorProviders);

// A layer-specific score must never be stored under its parent's TensorCombo.
internal sealed record LocalMapEvidence(string Recipe, string Source, string Directory, string[] Originals,
    string[] Providers, TensorRecipeLayout Layout, ModelResourceFootprint Footprint, double? SelectedProcessWallMs);

public partial class QuantizationService
{
    internal async Task<BenchmarkSnapshotRecord?> ScoreLocalMapAsync(BenchmarkSnapshotRecord context,
        TensorRecipe map, TensorRecipe parent, string[] providers, MapLineage lineage, Func<bool> admit, CancellationToken ct)
    {
        if (OneBitSearch.Disabled && map.Entries.Any(e => OneBitSearch.IsFormat(e.Type))) return null;
        var store = _tensorInventory!;
        string native = EnsureLocalSource();
        var indexed = InactiveMtp.Local!.Indexed;
        if (await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(native,ct) != indexed.Sha256)
            throw new InvalidDataException("Current source changed.");
        var originals = indexed.Tensors.ToDictionary(x => x.Name);
        if (parent.Sha256 != lineage.Parent) throw new InvalidDataException("Adaptive parent changed.");
        var inherited = parent.Entries.ToDictionary(e => e.TensorName);
        var overrides = new Dictionary<string,string>();
        var keep = new List<string>();
        var strict = Config.FreezeTensorNames.Concat(InactiveMtp.Names).ToHashSet(StringComparer.Ordinal);
        foreach (var e in map.Entries)
        {
            var t = originals[e.TensorName];
            if (t.Type == e.Type && t.Sha256 == e.PayloadSha256 && t.Length == e.Length)
                keep.Add(t.Name);
            else
            {
                bool sameAlpha = t.Length < e.Length && IncrementalSearch.InheritedAlpha(
                    new TensorRecipeEntry(t.Name,indexed.Sha256,t.Type,t.Shape,t.Length,t.Sha256),inherited[t.Name],e);
                if (strict.Contains(t.Name) || t.Type == e.Type || (t.Length <= e.Length && !sameAlpha) ||
                    Config.FreezeFormats.Contains(t.Type) &&
                    (Config.Current.Source.StrictExternalFreezeFormats || providers.Length == 0))
                    throw new InvalidDataException($"Unapproved adaptive substitution of {t.Name}.");
                overrides.Add(t.Name, e.BackingSourceSha256);
            }
        }
        var exact = store.ReadRecipe(map.Sha256) ?? store.ComposeRecipe(indexed.Sha256, overrides, strict, allowQwen4NativeSingletons: true);
        if (exact.Sha256 != map.Sha256 || exact.PrimarySourceSha256 != indexed.Sha256)
            throw new InvalidDataException("Adaptive inventory did not reproduce requested payloads.");
        var location = Path.Combine(_paths.BenchDir, "_increment-" + exact.Sha256);
        Directory.CreateDirectory(location);
        var prepared = await _tensorGraphBuilder!.PrepareSelectedAsync(exact, location, ct);
        if (!IncrementalSearch.Fits(prepared.Layout.SerializedBytes, indexed.Length, Config.ManualMaxPredictedSizeBytes))
            return null;
        if (InactiveMtp.Carrier is {} carrier && map.Entries.Any(t => carrier.Native.ContainsKey(t.TensorName) &&
            t.PayloadSha256 != inherited[t.TensorName].PayloadSha256))
            throw new InvalidDataException("Carrier edit changed an inactive tensor.");
        var protectedSource = InactiveMtp.Local.Metadata;
        foreach (var entry in exact.Entries.Where(x => overrides.ContainsKey(x.TensorName) &&
                     protectedSource.ProtectedTensors.ContainsKey(x.TensorName)))
            if (!SourceRelativeRecipePolicy.CanReleaseFormatFreeze(protectedSource, entry.TensorName, entry.Type, strict) ||
                SourceRelativeRecipePolicy.ProjectEncodedBytes(protectedSource, entry.TensorName, entry.Type) != entry.Length)
                throw new InvalidDataException("Adaptive release violates source policy.");
        var component = ModelResourceFootprint.ResolveExactSourceComponent(protectedSource, Config.ExactSourceComponentTensorNames);
        var footprint = ModelResourceFootprint.MeasureRecipe(prepared.Layout, exact, component);
        bool withheld = false;
        bool Reserve()
        {
            withheld = !admit();
            return !withheld;
        }
        var result = await _benchmarker.TryRunSelectedGraphAsync(context.Quant, store, prepared.Load,
            prepared.Layout, location, GetBaseLogitsDirectory(), false, ct, footprint, localMapSource: indexed.Sha256,
            admitLocal: Reserve);
        if (result == null && !withheld)
            throw new InvalidOperationException("No compatible selected evaluation route for the local map. Existing measurements are intact.");
        if (result == null) return null;
        var metrics = result.Perplexity["general"];
        var proof = new LocalMapEvidence(exact.Sha256, indexed.Sha256, location, keep.ToArray(),
            providers, prepared.Layout, footprint,
            result.StageMilliseconds?.TryGetValue("selected_process_wall",out var wall) == true ? wall : null);
        string edge = Path.Combine(location, "lineage-" + BenchmarkEvidenceService.HashJson(lineage) + ".json");
        if (!File.Exists(edge)) await BenchmarkEvidenceService.AtomicWriteAsync(edge, lineage, ct);
        await BenchmarkEvidenceService.AtomicWriteAsync(Path.Combine(location, "exact-map.json"), new
        {
            version = 1, sourceDirectory = exact.DirectorySha256, proof, exact.Entries, observation = result.Evidence!.SelectedGraph,
            result.StageMilliseconds, result.Evidence.IdentityHash
        }, ct);
        return new BenchmarkSnapshotRecord
        {
            Quant = context.Quant, Config = context.Config, NormalizedRecipeIdentity = exact.Sha256,
            EvidenceIdentityHash = result.Evidence.IdentityHash, IsHybrid = true, IsMaterializedTensorMapped = true,
            ProviderName = "MagicQuant", DisplayName = "MQ-local-" + exact.Sha256[..12],
            BaselineFamily = context.BaselineFamily, SizeBytes = checked((ulong)prepared.Layout.SerializedBytes),
            Kld = metrics.Kld ?? throw new InvalidDataException("Missing graph KLD."), Ppl = metrics.Ppl, LocalMap = proof
        };
    }

    private string EnsureLocalSource()
    {
        if (_tensorGraphSourcePath == null || _tensorInventory == null || _tensorGraphBuilder == null ||
            InactiveMtp.Local == null || _tensorGraphSourceSha256 != InactiveMtp.Local.Source)
            throw new InvalidOperationException("Adaptive discovery requires the current verified Qwen4 inventory.");
        return _tensorGraphSourcePath;
    }

    private async Task<ModelResourceFootprint?> ExportLocalMapAsync(ExportedArtifactRecord artifact,
        string output, CancellationToken ct)
    {
        var map = artifact.Snapshot.LocalMap!;
        string source = EnsureLocalSource();
        if (map.Source != _tensorGraphSourceSha256 ||
            await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(source,ct) != map.Source)
            throw new InvalidDataException("Adaptive source changed.");
        var store = _tensorInventory!;
        var recipe = store.ReadRecipe(map.Recipe) ?? throw new InvalidDataException("Missing selected graph.");
        var contract = BenchmarkEvidenceService.HashJson(new { map.Source, map.Recipe, Output = Path.GetFullPath(output),
            artifact.Snapshot.EvidenceIdentityHash, Config.FreezeFormats, Config.FreezeTensorNames });
        string receipt = Path.Combine(map.Directory, "export-" + contract + ".json");
        if (await MeasuredExportProof.ReadAsync(receipt, output, contract, ct) is { } prior)
        {
            artifact.VerifiedExport = prior;
            return ModelResourceFootprint.Restore(prior);
        }
        string work = Path.GetDirectoryName(output)!;
        var built = await new TensorRecipeExporter(_python, store).ExportWithMetadataAsync(map.Recipe, output, work,
            ct, false, null, null, map.Originals);
        var byName = built.Artifact.Tensors.ToDictionary(x => x.Name);
        if (built.Artifact.Length != map.Layout.SerializedBytes || byName.Count != recipe.Entries.Count ||
            recipe.Entries.Any(x => !byName.TryGetValue(x.TensorName, out var t) || t.Type != x.Type ||
                t.Shape != x.Shape || t.Length != x.Length || t.Sha256 != x.PayloadSha256))
            throw new InvalidDataException("Export differs from the evaluated payload map.");
        var tensors = map.Originals.ToDictionary(n => n, n => new ProtectedTensor(
            byName[n].Type, byName[n].Shape, byName[n].Length, byName[n].Sha256));
        string preservation = JsonSerializer.Serialize(new { Formats = Config.FreezeFormats,
            ExactNames = Config.FreezeTensorNames, Tensors = tensors });
        await File.WriteAllTextAsync(output + ".quantize.log.preservation.json", preservation, ct);
        artifact.VerifiedExport = MeasuredExportProof.Capture(output, contract, built.Artifact.Sha256,
            map.Footprint, byName.ToDictionary(x => x.Key,x => x.Value.Type), preservation,
            byName.ToDictionary(x => x.Key,x => x.Value.Length));
        if (artifact.VerifiedExport != null)
            await BenchmarkEvidenceService.AtomicWriteAsync(receipt, artifact.VerifiedExport, ct);
        return map.Footprint;
    }
}
