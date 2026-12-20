using System.Buffers;
using System.Security.Cryptography;
using Microsoft.Data.Sqlite;

namespace MagicQuant.Services;

internal sealed record TensorInventoryLocation(
    string Path, long FileLength, DateTime LastWriteUtc, string SourceSha256,
    string Revision, IndexedTensor Tensor)
{
    public async Task CopyVerifiedAsync(Stream destination, CancellationToken ct = default)
    {
        // The caller stages to a temporary destination and only publishes it on success.
        var info = new FileInfo(Path);
        VerifyStamp(info);
        await using var stream = new FileStream(Path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 0, FileOptions.Asynchronous | FileOptions.RandomAccess);
        if (stream.Length != FileLength)
            throw new InvalidDataException("Tensor backing file changed after indexing.");
        stream.Position = Tensor.Offset;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = ArrayPool<byte>.Shared.Rent(1024 * 1024);
        try
        {
            for (long remaining = Tensor.Length; remaining > 0;)
            {
                int count = (int)Math.Min(remaining, buffer.Length);
                var slice = buffer.AsMemory(0, count);
                await stream.ReadExactlyAsync(slice, ct);
                hash.AppendData(slice.Span);
                await destination.WriteAsync(slice, ct);
                remaining -= count;
            }
            VerifyStamp(info);
            if (!string.Equals(Convert.ToHexStringLower(hash.GetHashAndReset()), Tensor.Sha256, StringComparison.Ordinal))
                throw new InvalidDataException($"Tensor payload failed verification: {Tensor.Name}");
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private void VerifyStamp(FileInfo info)
    {
        info.Refresh();
        if (!info.Exists || info.Length != FileLength || info.LastWriteTimeUtc != LastWriteUtc)
            throw new InvalidDataException("Tensor backing file is missing or changed after indexing.");
    }
}

internal sealed partial class TensorInventoryStore
{
    private const int ApplicationId = 0x4D515449;
    private const int SchemaVersion = 5;
    private readonly string _connectionString;

    public TensorInventoryStore(string databasePath, bool pooling = true)
    {
        databasePath = Path.GetFullPath(databasePath);
        Directory.CreateDirectory(Path.GetDirectoryName(databasePath)!);
        _connectionString = new SqliteConnectionStringBuilder
        {
            DataSource = databasePath,
            ForeignKeys = true,
            Mode = SqliteOpenMode.ReadWriteCreate,
            Pooling = pooling,
        }.ToString();

        using var connection = Open();
        using var transaction = connection.BeginTransaction(deferred: false);
        int application = Convert.ToInt32(Scalar(connection, transaction, "PRAGMA application_id;"));
        int version = Convert.ToInt32(Scalar(connection, transaction, "PRAGMA user_version;"));
        if (application == 0 && version == 0 &&
            Convert.ToInt64(Scalar(connection, transaction, "SELECT count(*) FROM sqlite_schema;")) == 0)
        {
            using var command = Command(connection, transaction, $"""
                CREATE TABLE source (
                    sha TEXT NOT NULL PRIMARY KEY,
                    byte_count INTEGER NOT NULL CHECK (byte_count > 0),
                    directory_sha TEXT NOT NULL
                );
                CREATE TABLE location (
                    source_sha TEXT NOT NULL REFERENCES source(sha),
                    path TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    write_ticks INTEGER NOT NULL,
                    PRIMARY KEY (source_sha, path, revision)
                );
                CREATE TABLE payload (
                    id INTEGER PRIMARY KEY,
                    sha TEXT NOT NULL,
                    ggml_type TEXT NOT NULL,
                    shape TEXT NOT NULL,
                    byte_count INTEGER NOT NULL CHECK (byte_count > 0),
                    UNIQUE (sha, ggml_type, shape, byte_count)
                );
                CREATE TABLE tensor (
                    source_sha TEXT NOT NULL REFERENCES source(sha),
                    name TEXT NOT NULL,
                    byte_offset INTEGER NOT NULL CHECK (byte_offset > 0),
                    payload_id INTEGER NOT NULL REFERENCES payload(id),
                    PRIMARY KEY (source_sha, name)
                );
                CREATE INDEX tensor_payload ON tensor(payload_id);
                PRAGMA application_id = {ApplicationId};
                PRAGMA user_version = 1;
                """);
            command.ExecuteNonQuery();
            version = 1;
        }
        else if (application != ApplicationId || version is < 1 or > SchemaVersion)
        {
            throw new InvalidDataException("The file is not a supported MagicQuant tensor inventory.");
        }
        if (version == 1)
        {
            using var migration = Command(connection, transaction, $"""
                CREATE TABLE encoding (
                    request_sha TEXT NOT NULL PRIMARY KEY,
                    contract TEXT NOT NULL,
                    output_source TEXT NOT NULL,
                    output_name TEXT NOT NULL,
                    FOREIGN KEY (output_source, output_name) REFERENCES tensor(source_sha, name)
                );
                PRAGMA user_version = 2;
                """);
            migration.ExecuteNonQuery();
            version = 2;
        }
        if (version == 2)
        {
            using var migration = Command(connection, transaction, $"""
                CREATE TABLE recipe (
                    sha TEXT NOT NULL PRIMARY KEY,
                    primary_source TEXT NOT NULL REFERENCES source(sha),
                    directory_sha TEXT NOT NULL
                );
                CREATE TABLE recipe_tensor (
                    recipe_sha TEXT NOT NULL REFERENCES recipe(sha),
                    tensor_name TEXT NOT NULL,
                    backing_source_sha TEXT NOT NULL,
                    payload_id INTEGER NOT NULL REFERENCES payload(id),
                    PRIMARY KEY (recipe_sha, tensor_name),
                    FOREIGN KEY (backing_source_sha, tensor_name) REFERENCES tensor(source_sha, name)
                );
                CREATE INDEX recipe_tensor_payload ON recipe_tensor(payload_id);
                PRAGMA user_version = 3;
                """);
            migration.ExecuteNonQuery();
            version = 3;
        }
        if (version == 3)
        {
            using var migration = Command(connection, transaction, $"""
                CREATE TABLE graph_evaluation (
                    sha TEXT PRIMARY KEY NOT NULL,
                    recipe_sha TEXT NOT NULL REFERENCES recipe(sha),
                    contract TEXT NOT NULL
                );
                CREATE TABLE graph_observation (
                    evaluation_sha TEXT NOT NULL REFERENCES graph_evaluation(sha),
                    observation_id TEXT NOT NULL,
                    receipt TEXT NOT NULL,
                    PRIMARY KEY (evaluation_sha, observation_id)
                );
                PRAGMA user_version = 4;
                """);
            migration.ExecuteNonQuery();
        }
        if (version <= 4)
        {
            using var migration = Command(connection, transaction, $"""
                CREATE TABLE verified_file (
                    path TEXT NOT NULL PRIMARY KEY,
                    stamp TEXT NOT NULL,
                    source_sha TEXT NOT NULL REFERENCES source(sha)
                );
                PRAGMA user_version = {SchemaVersion};
                """);
            migration.ExecuteNonQuery();
        }
        transaction.Commit();
    }

    public void RegisterSource(IndexedTensorSource source, string revision, string? verifiedStamp = null) =>
        RegisterPack(source, revision, verifiedStamp, []);

    internal void RegisterPack(IndexedTensorSource source, string revision, string? verifiedStamp,
        IReadOnlyList<(TensorEncodingContract Request, string OutputTensorName)> encodings)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("sqlite.inventory.register-source");
        if (string.IsNullOrWhiteSpace(revision))
            throw new ArgumentException("A source revision or local provenance identity is required.", nameof(revision));
        using var connection = Open();
        using var transaction = connection.BeginTransaction(deferred: false);
        int inserted = Execute(connection, transaction, """
            INSERT INTO source(sha, byte_count, directory_sha) VALUES ($sha, $bytes, $directory)
            ON CONFLICT(sha) DO NOTHING;
            """, ("$sha", source.Sha256), ("$bytes", source.Length), ("$directory", source.DirectorySha256));
        if (inserted == 0)
        {
            var matches = Convert.ToInt64(Scalar(connection, transaction, """
                SELECT count(*) FROM source WHERE sha = $sha AND byte_count = $bytes AND directory_sha = $directory;
                """, ("$sha", source.Sha256), ("$bytes", source.Length), ("$directory", source.DirectorySha256)));
            if (matches != 1 || !EqualsExistingDirectory(connection, transaction, source))
                throw new InvalidDataException("Source digest is already registered with a conflicting directory.");
        }
        else
        {
            foreach (var tensor in source.Tensors)
            {
                var payload = new (string, object)[]
                {
                    ("$sha", tensor.Sha256), ("$type", tensor.Type), ("$shape", tensor.Shape), ("$bytes", tensor.Length)
                };
                Execute(connection, transaction, """
                    INSERT INTO payload(sha, ggml_type, shape, byte_count) VALUES ($sha, $type, $shape, $bytes)
                    ON CONFLICT(sha, ggml_type, shape, byte_count) DO NOTHING;
                    """, payload);
                Execute(connection, transaction, """
                    INSERT INTO tensor(source_sha, name, byte_offset, payload_id)
                    SELECT $source, $name, $offset, id FROM payload
                    WHERE sha = $sha AND ggml_type = $type AND shape = $shape AND byte_count = $bytes;
                    """, [..payload, ("$source", source.Sha256), ("$name", tensor.Name), ("$offset", tensor.Offset)]);
            }
        }
        Execute(connection, transaction, """
            INSERT INTO location(source_sha, path, revision, write_ticks) VALUES ($sha, $path, $revision, $ticks)
            ON CONFLICT(source_sha, path, revision) DO UPDATE SET write_ticks = excluded.write_ticks;
            """, ("$sha", source.Sha256), ("$path", source.Path), ("$revision", revision),
            ("$ticks", source.LastWriteUtc.Ticks));
        if (verifiedStamp != null)
            Execute(connection, transaction, """
                INSERT INTO verified_file(path, stamp, source_sha) VALUES ($path, $stamp, $sha)
                ON CONFLICT(path) DO UPDATE SET stamp = excluded.stamp, source_sha = excluded.source_sha;
                """, ("$path", source.Path), ("$stamp", verifiedStamp), ("$sha", source.Sha256));
        foreach (var (request, outputName) in encodings)
            RegisterEncoding(connection, transaction, request, source.Sha256, outputName);
        transaction.Commit();
    }

    internal (long Tensors, long Bytes) CountEncodedPayloads()
    {
        using var connection = Open();
        using var command = Command(connection, null, """
            SELECT count(*), COALESCE(sum(byte_count), 0) FROM payload p
            WHERE EXISTS (SELECT 1 FROM encoding e JOIN tensor t
                ON t.source_sha = e.output_source AND t.name = e.output_name WHERE t.payload_id = p.id);
            """);
        using var rows = command.ExecuteReader();
        return rows.Read() ? (rows.GetInt64(0), rows.GetInt64(1)) : (0, 0);
    }

    // Only recover previously attested durable packs. Other locations keep
    // their existing per-payload checks, including partially valid donors.
    internal async Task<bool> VerifyPackLocationAsync(TensorInventoryLocation location, string stamp,
        CancellationToken ct)
    {
        if (IsVerifiedLocation(location.Path, stamp, location.SourceSha256)) return true;
        if (!location.Revision.StartsWith("durable-encoded:", StringComparison.Ordinal)) return false;
        using (var connection = Open())
            if (!Equals(Scalar(connection, null, "SELECT source_sha FROM verified_file WHERE path = $path;",
                    ("$path", location.Path)), location.SourceSha256)) return false;

        using var claim = await ScratchDeviceWriterLease.AcquireScopedKeyAsync($"pack-verification:{stamp}", ct);
        if (LinuxEvidenceFileStamp.Read(location.Path) != stamp)
            throw new IOException("Pack changed before verification.");
        if (IsVerifiedLocation(location.Path, stamp, location.SourceSha256)) return true;

        // SHA-256 of the entire indexed source binds the directory and all
        // payloads. Never authorize a ctime change by metadata alone.
        var info = new FileInfo(location.Path);
        if (info.Length != location.FileLength || info.LastWriteTimeUtc != location.LastWriteUtc ||
            await BenchmarkEvidenceService.HashGraphInputAsync(location.Path, ct) != location.SourceSha256 ||
            LinuxEvidenceFileStamp.Read(location.Path) != stamp)
            throw new InvalidDataException("Retained tensor pack differs from its indexed source.");
        RecordVerifiedLocation(location, stamp);
        return true;
    }

    internal bool IsVerifiedLocation(string path, string stamp, string sourceSha256)
    {
        using var connection = Open();
        return Equals(Scalar(connection, null, """
            SELECT source_sha FROM verified_file WHERE path = $path AND stamp = $stamp;
            """, ("$path", path), ("$stamp", stamp)), sourceSha256);
    }

    internal void RecordVerifiedLocation(TensorInventoryLocation location, string stamp)
    {
        using var connection = Open();
        using var transaction = connection.BeginTransaction(deferred: false);
        int recorded = Execute(connection, transaction, """
            INSERT INTO verified_file(path, stamp, source_sha)
            SELECT path, $stamp, source_sha FROM location
            WHERE path = $path AND source_sha = $source AND revision = $revision AND write_ticks = $ticks
            ON CONFLICT(path) DO UPDATE SET stamp = excluded.stamp, source_sha = excluded.source_sha;
            """, ("$path", location.Path), ("$stamp", stamp), ("$source", location.SourceSha256),
            ("$revision", location.Revision), ("$ticks", location.LastWriteUtc.Ticks));
        if (recorded != 1)
            throw new InvalidDataException("Verified primary backing location no longer matches the inventory.");
        transaction.Commit();
    }

    internal IndexedTensorSource? ReadVerifiedSource(string path, string stamp)
    {
        using var connection = Open();
        using var transaction = connection.BeginTransaction(deferred: true);
        using var command = Command(connection, transaction, """
            SELECT s.sha, s.byte_count, s.directory_sha, min(l.write_ticks)
            FROM verified_file f JOIN source s ON s.sha = f.source_sha
            JOIN location l ON l.source_sha = s.sha AND l.path = f.path
            WHERE f.path = $path AND f.stamp = $stamp GROUP BY s.sha;
            """, ("$path", path), ("$stamp", stamp));
        string sha, directoryHash;
        long byteCount;
        DateTime writeTime;
        using (var source = command.ExecuteReader())
        {
            if (!source.Read())
                return null;
            sha = source.GetString(0);
            byteCount = source.GetInt64(1);
            directoryHash = source.GetString(2);
            writeTime = new DateTime(source.GetInt64(3), DateTimeKind.Utc);
        }

        using var directory = Command(connection, transaction, """
            SELECT t.name, p.ggml_type, p.shape, t.byte_offset, p.byte_count, p.sha
            FROM tensor t JOIN payload p ON p.id = t.payload_id
            WHERE t.source_sha = $sha ORDER BY t.byte_offset;
            """, ("$sha", sha));
        var tensors = new List<IndexedTensor>();
        using (var rows = directory.ExecuteReader())
            while (rows.Read())
                tensors.Add(new(rows.GetString(0), rows.GetString(1), rows.GetString(2),
                    rows.GetInt64(3), rows.GetInt64(4), rows.GetString(5)));
        transaction.Commit();
        if (tensors.Count == 0)
            throw new InvalidDataException("Retained source identity has no tensor directory.");
        return new(path, byteCount, writeTime, sha, directoryHash, tensors);
    }

    internal IReadOnlyList<string> FindVerifiedPaths(long serializedBytes)
    {
        using var connection = Open();
        using var command = Command(connection, null, """
            SELECT f.path FROM verified_file f JOIN source s ON s.sha = f.source_sha
            WHERE s.byte_count = $bytes ORDER BY f.path;
            """, ("$bytes", serializedBytes));
        using var rows = command.ExecuteReader();
        var paths = new List<string>();
        while (rows.Read())
            paths.Add(rows.GetString(0));
        return paths;
    }

    internal long? FindSourceLength(string sha256)
    {
        using var connection = Open();
        var value = Scalar(connection, null, "SELECT byte_count FROM source WHERE sha = $sha;", ("$sha", sha256));
        return value is long length ? length : null;
    }

    internal (long Length, string Sha256) GetDirectoryIdentity(string sourceSha256)
    {
        using var connection = Open();
        using var command = Command(connection, null, """
            SELECT MIN(t.byte_offset), s.directory_sha
            FROM source s JOIN tensor t ON t.source_sha = s.sha
            WHERE s.sha = $sha GROUP BY s.sha;
            """, ("$sha", sourceSha256));
        using var row = command.ExecuteReader();
        if (!row.Read() || row.GetInt64(0) <= 0)
            throw new InvalidDataException("The GGUF has no indexed directory extent.");
        return (row.GetInt64(0), row.GetString(1));
    }

    public IReadOnlyList<TensorInventoryLocation> Locate(string sourceSha256, string name) =>
        ReadLocations("""
            SELECT l.path, s.byte_count, l.write_ticks, l.revision, p.ggml_type,
                   p.shape, t.byte_offset, p.byte_count, p.sha, s.sha, t.name
            FROM tensor t JOIN source s ON s.sha = t.source_sha
            JOIN payload p ON p.id = t.payload_id JOIN location l ON l.source_sha = s.sha
            WHERE t.source_sha = $source AND t.name = $name ORDER BY l.path, l.revision;
            """, ("$source", sourceSha256), ("$name", name));

    public IReadOnlyList<TensorInventoryLocation> LocatePayload(TensorRecipeEntry entry) =>
        ReadLocations("""
            SELECT l.path, s.byte_count, l.write_ticks, l.revision, p.ggml_type,
                   p.shape, t.byte_offset, p.byte_count, p.sha, s.sha, t.name
            FROM payload p JOIN tensor t ON t.payload_id = p.id
            JOIN source s ON s.sha = t.source_sha JOIN location l ON l.source_sha = s.sha
            WHERE p.sha = $sha AND p.ggml_type = $type AND p.shape = $shape
                AND p.byte_count = $length AND t.name = $name
            ORDER BY (s.sha = $preferred) DESC, l.path, l.revision;
            """, ("$sha", entry.PayloadSha256), ("$type", entry.Type), ("$shape", entry.Shape),
            ("$length", entry.Length), ("$name", entry.TensorName), ("$preferred", entry.BackingSourceSha256));

    internal ILookup<string, TensorInventoryLocation> LocatePayloadBatch(IEnumerable<TensorRecipeEntry> entries)
    {
        string input = System.Text.Json.JsonSerializer.Serialize(entries.Select(entry =>
            new { entry.TensorName, entry.Type, entry.Shape, entry.Length, entry.PayloadSha256 }));
        var locations = ReadLocations("""
            SELECT l.path, s.byte_count, l.write_ticks, l.revision, p.ggml_type,
                   p.shape, t.byte_offset, p.byte_count, p.sha, s.sha, t.name
            FROM json_each($entries) expected
            JOIN payload p ON p.sha = json_extract(expected.value, '$.PayloadSha256')
                AND p.ggml_type = json_extract(expected.value, '$.Type')
                AND p.shape = json_extract(expected.value, '$.Shape')
                AND p.byte_count = json_extract(expected.value, '$.Length')
            JOIN tensor t ON t.payload_id = p.id AND t.name = json_extract(expected.value, '$.TensorName')
            JOIN source s ON s.sha = t.source_sha JOIN location l ON l.source_sha = s.sha
            ORDER BY t.name, l.path, l.revision;
            """, ("$entries", input));
        return locations.ToLookup(location => location.Tensor.Name, StringComparer.Ordinal);
    }

    internal ILookup<string, TensorInventoryLocation> LocateRecipeDonors(TensorRecipe recipe)
    {
        var expected = recipe.Entries.Where(entry => entry.BackingSourceSha256 != recipe.PrimarySourceSha256)
            .ToDictionary(entry => entry.TensorName, StringComparer.Ordinal);
        if (expected.Count == 0)
            return Array.Empty<TensorInventoryLocation>().ToLookup(location => location.Tensor.Name);

        var candidates = ReadLocations("""
            SELECT l.path, s.byte_count, l.write_ticks, l.revision, p.ggml_type,
                   p.shape, t.byte_offset, p.byte_count, p.sha, s.sha, t.name
            FROM recipe_tensor rt
            JOIN tensor t ON t.payload_id = rt.payload_id AND t.name = rt.tensor_name
            JOIN payload p ON p.id = t.payload_id JOIN source s ON s.sha = t.source_sha
            JOIN location l ON l.source_sha = s.sha
            WHERE rt.recipe_sha = $recipe AND rt.backing_source_sha <> $primary
            ORDER BY t.name, (s.sha = rt.backing_source_sha) DESC, l.path, l.revision;
            """, ("$recipe", recipe.Sha256), ("$primary", recipe.PrimarySourceSha256));
        return candidates.Where(location => expected.TryGetValue(location.Tensor.Name, out var entry) &&
                (entry.Type, entry.Shape, entry.Length, entry.PayloadSha256) ==
                (location.Tensor.Type, location.Tensor.Shape, location.Tensor.Length, location.Tensor.Sha256))
            .ToLookup(location => location.Tensor.Name, StringComparer.Ordinal);
    }

    private IReadOnlyList<TensorInventoryLocation> ReadLocations(
        string query, params (string Name, object Value)[] parameters)
    {
        using var connection = Open();
        using var command = Command(connection, null, query, parameters);
        using var rows = command.ExecuteReader();
        var locations = new List<TensorInventoryLocation>();
        while (rows.Read())
            locations.Add(ReadLocation(rows));
        return locations;
    }

    private static TensorInventoryLocation ReadLocation(SqliteDataReader row) =>
        new(row.GetString(0), row.GetInt64(1), new(row.GetInt64(2), DateTimeKind.Utc),
            row.GetString(9), row.GetString(3), new(row.GetString(10), row.GetString(4), row.GetString(5),
                row.GetInt64(6), row.GetInt64(7), row.GetString(8)));

    private static bool EqualsExistingDirectory(SqliteConnection connection, SqliteTransaction transaction,
        IndexedTensorSource source)
    {
        using var command = Command(connection, transaction, """
            SELECT t.name, p.ggml_type, p.shape, t.byte_offset, p.byte_count, p.sha
            FROM tensor t JOIN payload p ON p.id = t.payload_id WHERE t.source_sha = $source ORDER BY t.byte_offset;
            """, ("$source", source.Sha256));
        using var rows = command.ExecuteReader();
        foreach (var tensor in source.Tensors.OrderBy(t => t.Offset))
        {
            if (!rows.Read() || tensor != new IndexedTensor(rows.GetString(0), rows.GetString(1), rows.GetString(2),
                rows.GetInt64(3), rows.GetInt64(4), rows.GetString(5)))
                return false;
        }
        return !rows.Read();
    }

    private SqliteConnection Open()
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("sqlite.inventory.open");
        var connection = new SqliteConnection(_connectionString);
        try
        {
            connection.Open();
            return connection;
        }
        catch
        {
            connection.Dispose();
            throw;
        }
    }

    private static SqliteCommand Command(SqliteConnection connection, SqliteTransaction? transaction,
        string text, params (string Name, object Value)[] parameters)
    {
        var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = text;
        foreach (var (name, value) in parameters)
            command.Parameters.AddWithValue(name, value);
        return command;
    }

    private static object? Scalar(SqliteConnection connection, SqliteTransaction? transaction,
        string text, params (string Name, object Value)[] parameters)
    {
        using var command = Command(connection, transaction, text, parameters);
        return command.ExecuteScalar();
    }

    private static int Execute(SqliteConnection connection, SqliteTransaction transaction,
        string text, params (string Name, object Value)[] parameters)
    {
        using var command = Command(connection, transaction, text, parameters);
        return command.ExecuteNonQuery();
    }
}
