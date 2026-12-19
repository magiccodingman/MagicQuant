using System.Collections.Concurrent;
using MQ.DB.Models;

namespace MagicQuant.Services;

// Only a reviewed evaluator/source pair can establish inactivity. An architecture
// declaring NextN layers is insufficient on its own (e.g. speculative decoding).
internal sealed class InactiveMtp
{
    internal static InactiveMtp? Current { get; private set; }
    // Carrier-only accounting never enters ordinary measurement or construction identities.
    internal static InactiveMtp? Carrier { get; private set; }
    internal static InactiveMtp? Local => Current ?? Carrier;
    internal static string? WithoutNextNSource { get; private set; }
    internal static void Reset() { Current = Carrier = null; WithoutNextNSource = null; }
    internal static bool Contains(string name) => Current?.Native.ContainsKey(name) == true;
    internal static IEnumerable<string> Names => Current?.Native.Keys.AsEnumerable() ?? [];
    internal static object? Identity => Current is { } m ? new { Version = 1, m.Source, m.Evaluator } : null;
    internal readonly Dictionary<string, IndexedTensor> Native;
    internal readonly long Bytes;
    internal readonly long ComponentBytes;
    internal readonly IndexedTensorSource Indexed;
    internal readonly GgufTensorReadResult Metadata;
    internal readonly ConcurrentDictionary<string,string> Recipes = new();
    internal readonly ConcurrentDictionary<string,long> PayloadBytes = new();
    internal readonly long SourceBytes;
    internal readonly string Source, Evaluator;
    private readonly TensorInventoryStore _store;
    private readonly ConcurrentDictionary<string,long> _historical = new();
    private readonly ConcurrentDictionary<string,long> _delta = new();

    internal static string[] Resolve(GgufTensorReadResult metadata, string evaluator, string reviewed)
    {
        if (metadata.Architecture != "qwen4exp" || string.IsNullOrEmpty(reviewed) || evaluator != reviewed ||
            metadata.BlockCount is not int blocks || metadata.NextnPredictLayers is not int count ||
            count <= 0 || count >= blocks) return [];
        return metadata.TensorTypes.Keys.Where(name =>
        {
            var fields = name.Split('.', 3);
            return fields.Length == 3 && fields[0] == "blk" && int.TryParse(fields[1], out int n)
                && n >= blocks - count && n < blocks;
        }).Order(StringComparer.Ordinal).ToArray();
    }

    private InactiveMtp(TensorInventoryStore store, IndexedTensorSource source, string[] names, string evaluator, GgufTensorReadResult metadata)
    {
        _store = store;
        Indexed = source;
        Metadata = metadata;
        GgufMetadataReader.BindIndexedProtectedPayloads(metadata, source);
        ComponentBytes = ModelResourceFootprint.ResolveExactSourceComponent(metadata, Config.ExactSourceComponentTensorNames)
            .Values.Sum(t => t.ByteCount);
        var byName = source.Tensors.ToDictionary(t => t.Name);
        Native = names.ToDictionary(n => n, n => byName[n]);
        Bytes = Native.Values.Sum(t => t.Length);
        SourceBytes = source.Length;
        Source = source.Sha256;
        Evaluator = evaluator;
    }

    internal static async Task ConfigureAsync(TensorInventoryStore? store, IndexedTensorSource? source,
        GgufTensorReadResult metadata, CancellationToken ct)
    {
        Reset();
        if (store == null || source == null) return;
        if (metadata.NextnPredictLayers == 0) WithoutNextNSource = source.Sha256;
        if (MtpSourceMigration.For(source.Sha256) is not { } migration)
        {
            if (Config.Current.Discovery.Incremental is { ParentRelative:true } options)
            {
                string tool = await BenchmarkEvidenceService.ToolchainHashAsync("llama-perplexity", ct);
                var omitted = Resolve(metadata,tool,options.ReviewedInactiveEvaluatorSha256 ?? "");
                if (metadata.NextnPredictLayers > 0 && omitted.Length == 0)
                    throw new InvalidDataException("No compatible inactive MTP route for carrier search.");
                Carrier = new(store,source,omitted,tool,metadata);
            }
            return;
        }
        var evaluator = await BenchmarkEvidenceService.ToolchainHashAsync("llama-perplexity", ct);
        var names = Resolve(metadata, evaluator, migration.Evaluator);
        if (names.Length == 0) return;
        Current = new(store, source, names, evaluator, metadata);
    }

    internal static bool SameTrunk(TensorRecipe prior, TensorRecipe revised,
        IReadOnlyDictionary<string, IndexedTensor> native)
    {
        return prior.DirectorySha256 == revised.DirectorySha256 && prior.Entries.Count == revised.Entries.Count &&
            revised.Entries.Count(t => native.ContainsKey(t.TensorName)) == native.Count &&
            prior.Entries.Zip(revised.Entries).All(pair =>
            {
                var (old, next) = pair;
                if (old.TensorName != next.TensorName || old.Shape != next.Shape) return false;
                return native.TryGetValue(next.TensorName, out var mtp)
                    ? next.Type == mtp.Type && next.Length == mtp.Length && next.PayloadSha256 == mtp.Sha256
                    : old.Type == next.Type && old.Length == next.Length && old.PayloadSha256 == next.PayloadSha256;
            });
    }

    internal ulong Project(ulong bytes, BenchmarkEvidenceManifest? evidence)
    {
        if (evidence?.SelectedGraph is not { } graph || evidence.EvaluatorHash != Evaluator) return bytes;
        if (graph.ProjectedSerializedBytes != checked((long)bytes))
            throw new InvalidDataException("Graph size does not match measured size.");
        long delta = _delta.GetOrAdd(graph.RecipeSha256, id =>
            _store.NativeMtpDelta(id, Native));
        Recipes[evidence.IdentityHash] = graph.RecipeSha256;
        _historical[evidence.IdentityHash] = delta;
        return checked((ulong)((long)bytes + delta));
    }

    internal static ulong Projected(ulong bytes, string? evidenceId) =>
        evidenceId != null && Current != null && Current._historical.TryGetValue(evidenceId, out long delta)
            ? checked((ulong)((long)bytes + delta)) : bytes;
}

internal sealed partial class TensorInventoryStore
{
    // Cheap negative filter only. A retained recipe still requires exact observation compatibility.
    internal bool HasRetainedRecipe(string sha)
    {
        using var connection = Open();
        using var cmd = connection.CreateCommand();
        cmd.CommandText = "SELECT 1 FROM recipe WHERE sha = $sha";
        cmd.Parameters.AddWithValue("$sha", sha);
        return cmd.ExecuteScalar() != null;
    }

    // Indexed recipe/name lookups only. No payload reads. The reviewed source
    // uses GGUF 32-byte alignment. Refuse unaligned substitutions.
    internal long NativeMtpDelta(string recipe, Dictionary<string,IndexedTensor> native)
    {
        using var connection = Open();
        using var cmd = connection.CreateCommand();
        cmd.Parameters.AddWithValue("$recipe", recipe);
        var keys = native.Keys.Select((name, i) =>
        {
            string key = "$n" + i;
            cmd.Parameters.AddWithValue(key, name);
            return key;
        }).ToArray();
        cmd.CommandText = $"""
            SELECT t.tensor_name, p.byte_count FROM recipe_tensor t JOIN payload p ON t.payload_id=p.id
            WHERE t.recipe_sha=$recipe AND t.tensor_name IN ({string.Join(",", keys)})
            """;
        using var rows = cmd.ExecuteReader();
        long delta = 0;
        int count = 0;
        while (rows.Read())
        {
            long change = native[rows.GetString(0)].Length - rows.GetInt64(1);
            if (change % 32 != 0) throw new InvalidDataException("MTP layout requires alignment metadata.");
            delta = checked(delta + change);
            count++;
        }
        if (count != native.Count) throw new InvalidDataException("Incomplete MTP graph coordinates.");
        return delta;
    }
}
