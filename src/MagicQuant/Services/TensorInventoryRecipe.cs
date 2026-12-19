using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Data.Sqlite;

namespace MagicQuant.Services;

internal sealed record TensorRecipeEntry(string TensorName, string BackingSourceSha256, string Type,
    string Shape, long Length, string PayloadSha256);

internal sealed record TensorRecipe(string Sha256, string PrimarySourceSha256, string DirectorySha256,
    IReadOnlyList<TensorRecipeEntry> Entries);

internal sealed partial class TensorInventoryStore
{
    // Callers must check whole-model donor compatibility before proposing overrides.
    public TensorRecipe ComposeRecipe(string primarySha256, IReadOnlyDictionary<string, string> overrides,
        IReadOnlySet<string> protectedNames, bool allowQwen4NativeSingletons = false)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("recipe.compose");
        using var db = Open();
        using var transaction = db.BeginTransaction(deferred: false);
        var directory = Scalar(db, transaction, "SELECT directory_sha FROM source WHERE sha = $sha;",
            ("$sha", primarySha256)) as string
            ?? throw new InvalidDataException("Recipe primary source has no inventory receipt.");
        var inventory = ReadRecipeEntries(db, transaction, """
            SELECT t.name, t.source_sha, p.ggml_type, p.shape, p.byte_count, p.sha, p.id
            FROM tensor t JOIN payload p ON p.id = t.payload_id WHERE t.source_sha = $source ORDER BY t.name;
            """, ("$source", primarySha256));
        if (inventory.Count == 0)
            throw new InvalidDataException("Recipe primary source has no tensors.");
        var byName = inventory.ToDictionary(item => item.Entry.TensorName, StringComparer.Ordinal);
        foreach (var (name, source) in overrides)
        {
            if (!byName.TryGetValue(name, out var primary))
                throw new InvalidDataException($"Recipe override is not in the primary inventory: {name}");
            var match = ReadRecipeEntries(db, transaction, """
                SELECT t.name, t.source_sha, p.ggml_type, p.shape, p.byte_count, p.sha, p.id
                FROM tensor t JOIN payload p ON p.id = t.payload_id WHERE t.source_sha = $source AND t.name = $name;
                """, ("$source", source), ("$name", name));
            if (match.Count != 1 || (match[0].Entry.Shape != primary.Entry.Shape &&
                !(allowQwen4NativeSingletons && IsQwen4NativeSingleton(primary.Entry, match[0].Entry))))
                throw new InvalidDataException($"Recipe override has no compatible extent: {name}");
            if (match[0].PayloadId == primary.PayloadId)
                continue;
            if (protectedNames.Contains(name))
                throw new InvalidDataException($"Recipe cannot override protected tensor: {name}");
            byName[name] = match[0];
        }
        var resolved = byName.Values.OrderBy(t => t.Entry.TensorName, StringComparer.Ordinal).ToArray();
        string recipeHash = IdentifyRecipe(directory, resolved.Select(row => row.Entry));
        if (Execute(db, transaction, """
            INSERT INTO recipe(sha, primary_source, directory_sha) VALUES ($sha, $primary, $dir)
            ON CONFLICT(sha) DO NOTHING;
            """, ("$sha", recipeHash), ("$primary", primarySha256), ("$dir", directory)) == 1)
        {
            foreach (var row in resolved)
                Execute(db, transaction, """
                    INSERT INTO recipe_tensor(recipe_sha, tensor_name, backing_source_sha, payload_id)
                    VALUES ($recipe, $name, $backing, $id);
                    """, ("$recipe", recipeHash), ("$name", row.Entry.TensorName),
                    ("$backing", row.Entry.BackingSourceSha256), ("$id", row.PayloadId));
        }
        var recipe = ReadRecipe(db, transaction, recipeHash)
            ?? throw new InvalidDataException("Recipe publication failed.");
        if (recipe.DirectorySha256 != directory || recipe.Entries.Count != resolved.Length ||
            !recipe.Entries.Zip(resolved).All(pair => pair.First with
                { BackingSourceSha256 = pair.Second.Entry.BackingSourceSha256 } == pair.Second.Entry))
            throw new InvalidDataException("A persisted recipe has conflicting effective payloads.");
        transaction.Commit();
        return recipe;
    }

    internal static bool IsQwen4NativeSingleton(TensorRecipeEntry source, TensorRecipeEntry projected) =>
        IsQwen4SingletonGateName(source.TensorName) && projected.TensorName == source.TensorName &&
        source is { Type: "F32", Shape: "2048,1", Length: 8192 } &&
        projected is { Type: "F32", Shape: "2048", Length: 8192 } &&
        source.PayloadSha256 == projected.PayloadSha256;

    private static bool IsQwen4SingletonGateName(string name)
    {
        var fields = name.Split('.');
        return fields is ["blk", _, "ffn_gate_inp_shexp", "weight"] &&
            int.TryParse(fields[1], System.Globalization.NumberStyles.None,
                System.Globalization.CultureInfo.InvariantCulture, out _);
    }

    public TensorRecipe? ReadRecipe(string sha256)
    {
        using var db = Open();
        using var transaction = db.BeginTransaction(deferred: true);
        var recipe = ReadRecipe(db, transaction, sha256);
        transaction.Commit();
        return recipe;
    }

    internal static TensorRecipe? ReadRecipe(SqliteConnection db, SqliteTransaction transaction, string sha256)
    {
        string primary, directory;
        using (var command = Command(db, transaction, "SELECT primary_source, directory_sha FROM recipe WHERE sha = $sha;",
            ("$sha", sha256)))
        using (var row = command.ExecuteReader())
        {
            if (!row.Read())
                return null;
            primary = row.GetString(0);
            directory = row.GetString(1);
        }
        var entries = ReadRecipeEntries(db, transaction, """
            SELECT t.tensor_name, t.backing_source_sha, p.ggml_type, p.shape, p.byte_count, p.sha, p.id
            FROM recipe_tensor t JOIN payload p ON p.id = t.payload_id
            WHERE t.recipe_sha = $sha ORDER BY t.tensor_name;
            """, ("$sha", sha256));
        var ordered = entries.Select(x => x.Entry).OrderBy(x => x.TensorName, StringComparer.Ordinal).ToArray();
        if (ordered.Length == 0 || IdentifyRecipe(directory, ordered) != sha256)
            throw new InvalidDataException("Persisted recipe failed its effective payload identity check.");
        return new(sha256, primary, directory, ordered);
    }

    internal static string IdentifyRecipe(string directory, IEnumerable<TensorRecipeEntry> entries)
    {
        return Convert.ToHexStringLower(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(new
        {
            Version = 1,
            Directory = directory,
            Tensors = entries.Select(x => new
            {
                x.TensorName, x.Type, x.Shape, x.Length, x.PayloadSha256,
            }),
        })));
    }

    private static List<(TensorRecipeEntry Entry, long PayloadId)> ReadRecipeEntries(
        SqliteConnection db, SqliteTransaction transaction, string query, params (string, object)[] parameters)
    {
        using var command = Command(db, transaction, query, parameters);
        using var rows = command.ExecuteReader();
        var result = new List<(TensorRecipeEntry, long)>();
        while (rows.Read())
            result.Add((new(rows.GetString(0), rows.GetString(1), rows.GetString(2), rows.GetString(3),
                rows.GetInt64(4), rows.GetString(5)), rows.GetInt64(6)));
        return result;
    }
}
