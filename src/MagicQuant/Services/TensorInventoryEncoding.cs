using Microsoft.Data.Sqlite;

namespace MagicQuant.Services;

internal sealed partial class TensorInventoryStore
{
    public void RegisterEncoding(TensorEncodingContract request, string outputSourceSha256, string outputTensorName) =>
        RegisterEncodings(outputSourceSha256, [(request, outputTensorName)]);

    internal void RegisterEncodings(string outputSourceSha256,
        IReadOnlyList<(TensorEncodingContract Request, string OutputTensorName)> encodings)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("sqlite.inventory.register-encoding-batch");
        using var connection = Open();
        using var transaction = connection.BeginTransaction(deferred: false);
        foreach (var (request, outputTensorName) in encodings)
            RegisterEncoding(connection, transaction, request, outputSourceSha256, outputTensorName);
        transaction.Commit();
        trace?.SetOutcome(new { count = encodings.Count });
    }

    private static void RegisterEncoding(SqliteConnection connection, SqliteTransaction transaction,
        TensorEncodingContract request, string outputSourceSha256, string outputTensorName)
    {
        var (identity, contract) = request.Identify();
        using (var verify = Command(connection, transaction, """
            SELECT i.sha, i.shape, o.ggml_type, o.shape
            FROM tensor a JOIN payload i ON i.id = a.payload_id
            JOIN tensor b ON b.source_sha = $out_source AND b.name = $out_name
            JOIN payload o ON o.id = b.payload_id
            WHERE a.source_sha = $source AND a.name = $name
              AND EXISTS (SELECT 1 FROM location l WHERE l.source_sha = a.source_sha AND l.revision = $revision);
            """, ("$out_source", outputSourceSha256), ("$out_name", outputTensorName),
            ("$source", request.SourceSha256.ToLowerInvariant()), ("$name", request.TensorName),
            ("$revision", request.SourceRevision)))
        using (var row = verify.ExecuteReader())
        {
            if (!row.Read() || !string.Equals(row.GetString(0), request.SourcePayloadSha256, StringComparison.OrdinalIgnoreCase) ||
                row.GetString(1) != row.GetString(3) ||
                !string.Equals(row.GetString(2), request.TargetType, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Encoding source receipt or output tensor conflicts with the request.");
        }
        foreach (var dependency in request.Dependencies)
        {
            if (Convert.ToInt64(Scalar(connection, transaction, """
                SELECT count(*) FROM tensor t JOIN payload p ON p.id = t.payload_id
                WHERE t.source_sha = $source AND t.name = $name AND p.sha = $sha;
                """, ("$source", request.SourceSha256.ToLowerInvariant()), ("$name", dependency.TensorName),
                ("$sha", dependency.PayloadSha256.ToLowerInvariant()))) != 1)
                throw new InvalidDataException($"Dependent tensor does not match the source receipt: {dependency.TensorName}");
        }

        Execute(connection, transaction, """
            INSERT INTO encoding(request_sha, contract, output_source, output_name)
            VALUES ($request, $contract, $source, $name) ON CONFLICT(request_sha) DO NOTHING;
            """, ("$request", identity), ("$contract", contract), ("$source", outputSourceSha256), ("$name", outputTensorName));
        if (Convert.ToInt64(Scalar(connection, transaction, """
            SELECT count(*) FROM encoding e
            JOIN tensor retained ON retained.source_sha = e.output_source AND retained.name = e.output_name
            JOIN tensor candidate ON candidate.source_sha = $source AND candidate.name = $name
            WHERE e.request_sha = $request AND e.contract = $contract AND retained.payload_id = candidate.payload_id;
            """, ("$request", identity), ("$contract", contract), ("$source", outputSourceSha256), ("$name", outputTensorName))) != 1)
            throw new InvalidDataException("An existing encoding contract produced different payload bytes.");
    }

    public IReadOnlyList<TensorInventoryLocation> FindEncoding(TensorEncodingContract request)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("encoding.lookup");
        var (identity, contract) = request.Identify();
        using var connection = Open();
        using var command = Command(connection, null, """
            SELECT e.output_name, e.output_source, p.ggml_type, p.shape, p.byte_count, p.sha
            FROM encoding e
            JOIN tensor t ON t.source_sha = e.output_source AND t.name = e.output_name
            JOIN payload p ON p.id = t.payload_id
            WHERE e.request_sha = $identity AND e.contract = $contract;
            """, ("$identity", identity), ("$contract", contract));
        using var row = command.ExecuteReader();
        if (!row.Read())
            return [];
        return LocatePayload(new(row.GetString(0), row.GetString(1), row.GetString(2), row.GetString(3),
            row.GetInt64(4), row.GetString(5)));
    }
    internal async Task<IReadOnlyList<string>?> CaptureVerifiedEncodingReadinessAsync(string sourceSha256,
        string sourcePath, CancellationToken ct)
    {
        string? sourceStamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(sourcePath, ct);
        if (sourceStamp == null || !IsVerifiedLocation(sourcePath, sourceStamp, sourceSha256))
            return null;

        var catalog = new Dictionary<(string Path, string Stamp), List<string>>();
        using (var connection = Open())
        using (var command = Command(connection, null, """
            SELECT e.request_sha, f.path, f.stamp
            FROM encoding e
            JOIN tensor output ON output.source_sha = e.output_source AND output.name = e.output_name
            JOIN tensor t ON t.payload_id = output.payload_id AND t.name = output.name
            JOIN verified_file f ON f.source_sha = t.source_sha
            WHERE json_extract(e.contract, '$.SourceSha256') = $source;
            """, ("$source", sourceSha256)))
        using (var rows = command.ExecuteReader())
        {
            while (rows.Read())
            {
                var file = (rows.GetString(1), rows.GetString(2));
                if (!catalog.TryGetValue(file, out var contracts))
                    catalog.Add(file, contracts = []);
                contracts.Add(rows.GetString(0));
            }
        }

        var ready = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (file, contracts) in catalog)
        {
            ct.ThrowIfCancellationRequested();
            if (await BenchmarkEvidenceService.ReadLinuxFileStampAsync(file.Path, ct) == file.Stamp)
                ready.UnionWith(contracts);
        }
        return await BenchmarkEvidenceService.ReadLinuxFileStampAsync(sourcePath, ct) == sourceStamp
            ? ready.Order(StringComparer.Ordinal).ToArray()
            : null;
    }

    internal ILookup<TensorEncodingContract, TensorInventoryLocation> FindEncodingBatch(
        IReadOnlyList<TensorEncodingContract> requests)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("encoding.lookup-batch");
        string input = System.Text.Json.JsonSerializer.Serialize(requests.Select(request =>
        {
            var (digest, canonical) = request.Identify();
            return new { digest, canonical };
        }));
        using var connection = Open();
        using var command = Command(connection, null, """
            SELECT l.path, s.byte_count, l.write_ticks, l.revision, p.ggml_type,
                   p.shape, t.byte_offset, p.byte_count, p.sha, s.sha, t.name,
                   request.key
            FROM json_each($requests) request
            JOIN encoding e ON e.request_sha = json_extract(request.value, '$.digest')
                AND e.contract = json_extract(request.value, '$.canonical')
            JOIN tensor preferred ON preferred.source_sha = e.output_source AND preferred.name = e.output_name
            JOIN tensor t ON t.payload_id = preferred.payload_id AND t.name = preferred.name
            JOIN payload p ON p.id = t.payload_id JOIN source s ON s.sha = t.source_sha
            JOIN location l ON l.source_sha = t.source_sha
            ORDER BY request.key, (s.sha = e.output_source) DESC, l.path, l.revision;
            """, ("$requests", input));
        using var rows = command.ExecuteReader();
        var matches = new List<(TensorEncodingContract Request, TensorInventoryLocation Location)>();
        while (rows.Read())
            matches.Add((requests[rows.GetInt32(11)], ReadLocation(rows)));
        trace?.SetOutcome(new { requests = requests.Count, locations = matches.Count });
        return matches.ToLookup(match => match.Request, match => match.Location);
    }
}
