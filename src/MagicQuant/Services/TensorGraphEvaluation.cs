using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;

namespace MagicQuant.Services;

internal enum TensorGraphEvaluationRoute
{
    FreshOrdinary = 1,
    FreshSelected = 2,
}

internal sealed record TensorGraphEvaluationContract(
    string RecipeSha256, TensorGraphEvaluationRoute Route, string ReferenceSha256, string CorpusSha256,
    string CoordinatesSha256, string RuntimeSha256, string SettingsSha256, string ExecutionPlacement,
    int ActualOffloadLayers, string? RuntimeToolchainSha256 = null)
{
    public (string Sha256, string Json) Identify()
    {
        if (!Enum.IsDefined(Route) || string.IsNullOrWhiteSpace(ExecutionPlacement) || ActualOffloadLayers < 0)
            throw new InvalidDataException("An exact qualified evaluation route and placement are required.");
        string json = JsonSerializer.Serialize(new
        {
            Version = 1,
            RecipeSha256 = Digest(RecipeSha256), Route, ReferenceSha256 = Digest(ReferenceSha256),
            CorpusSha256 = Digest(CorpusSha256), CoordinatesSha256 = Digest(CoordinatesSha256),
            RuntimeSha256 = Digest(RuntimeSha256), SettingsSha256 = Digest(SettingsSha256),
            ExecutionPlacement, ActualOffloadLayers,
        });
        if (RuntimeToolchainSha256 != null)
            json = JsonSerializer.Serialize(new { Version = 2, Evaluation = json, Toolchain = Digest(RuntimeToolchainSha256) });
        return (Convert.ToHexStringLower(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(json))), json);
    }

    private static string Digest(string digest) => digest is { Length: 64 } && digest.All(Uri.IsHexDigit)
        ? digest.ToLowerInvariant()
        : throw new InvalidDataException("Evaluation identity requires complete SHA-256 digests.");
}

internal sealed record GraphPositionTrace(string CoordinatesSha256, string TraceSha256, int PositionCount, double MeanKld)
{
    public static GraphPositionTrace Read(ReadOnlySpan<byte> raw)
    {
        if (raw.Length < 16)
            throw new InvalidDataException("Truncated positional trace header.");
        int context = BinaryPrimitives.ReadInt32LittleEndian(raw);
        int blocks = BinaryPrimitives.ReadInt32LittleEndian(raw[4..]);
        int vocabulary = BinaryPrimitives.ReadInt32LittleEndian(raw[8..]);
        int count = BinaryPrimitives.ReadInt32LittleEndian(raw[12..]);
        if (context < 4 || context % 2 != 0 || blocks < 1 || vocabulary < 1 || count < 1 ||
            count != (long)blocks * (context / 2 - 1))
            throw new InvalidDataException("Unexpected positional trace coordinates.");
        long prefixLength = 16 + 4L * context * blocks;
        if (prefixLength > raw.Length || raw.Length != prefixLength + 8L * count)
            throw new InvalidDataException("Positional trace length does not match its coordinate count.");

        int prefix = (int)prefixLength;
        double sum = 0;
        for (int i = 0; i < count * 2; i++)
        {
            float value = BinaryPrimitives.ReadSingleLittleEndian(raw[(prefix + i * 4)..]);
            if (!float.IsFinite(value))
                throw new InvalidDataException("Positional trace contains a non-finite value.");
            if (i < count)
                sum += value;
        }
        return new(Convert.ToHexStringLower(SHA256.HashData(raw[..prefix])),
            Convert.ToHexStringLower(SHA256.HashData(raw)), count, sum / count);
    }
}

internal sealed record TensorGraphObservation(Guid ObservationId, GraphPositionTrace Trace, double Perplexity,
    int ActualOffloadLayers, string LogSha256, DateTimeOffset CompletedUtc, bool IntentionalRepeat,
    string? StandaloneArtifactSha256 = null);

internal sealed partial class TensorInventoryStore
{
    public void RecordEvaluation(TensorGraphEvaluationContract contract, TensorGraphObservation observation)
    {
        var (id, json) = contract.Identify();
        ValidateObservation(contract, observation);
        string receipt = JsonSerializer.Serialize(observation);
        using var db = Open();
        using var transaction = db.BeginTransaction(deferred: false);
        Execute(db, transaction, """
            INSERT INTO graph_evaluation(sha, recipe_sha, contract) VALUES ($sha, $recipe, $contract)
            ON CONFLICT(sha) DO NOTHING;
            """, ("$sha", id), ("$recipe", contract.RecipeSha256.ToLowerInvariant()), ("$contract", json));
        if (!Equals(Scalar(db, transaction, "SELECT contract FROM graph_evaluation WHERE sha = $sha;", ("$sha", id)), json))
            throw new InvalidDataException("Evaluation identity has conflicting input evidence.");
        Execute(db, transaction, """
            INSERT INTO graph_observation(evaluation_sha, observation_id, receipt) VALUES ($sha, $id, $receipt)
            ON CONFLICT(evaluation_sha, observation_id) DO NOTHING;
            """, ("$sha", id), ("$id", observation.ObservationId.ToString("N")), ("$receipt", receipt));
        if (!Equals(Scalar(db, transaction, """
            SELECT receipt FROM graph_observation WHERE evaluation_sha = $sha AND observation_id = $id;
            """, ("$sha", id), ("$id", observation.ObservationId.ToString("N"))), receipt))
            throw new InvalidDataException("Observation identity has conflicting metrics.");
        transaction.Commit();
    }

    public IReadOnlyList<TensorGraphObservation> FindEvaluations(TensorGraphEvaluationContract contract, bool intentionalRepeat)
    {
        if (intentionalRepeat)
            return [];
        var (id, json) = contract.Identify();
        using var db = Open();
        using var command = Command(db, null, """
            SELECT o.receipt FROM graph_observation o JOIN graph_evaluation e ON e.sha = o.evaluation_sha
            WHERE e.sha = $sha AND e.contract = $contract ORDER BY o.observation_id;
            """, ("$sha", id), ("$contract", json));
        using var rows = command.ExecuteReader();
        var results = new List<TensorGraphObservation>();
        while (rows.Read())
        {
            var observation = JsonSerializer.Deserialize<TensorGraphObservation>(rows.GetString(0))
                ?? throw new InvalidDataException("Missing graph evaluation observation.");
            ValidateObservation(contract, observation);
            results.Add(observation);
        }
        return results;
    }

    private static void ValidateObservation(TensorGraphEvaluationContract contract, TensorGraphObservation observation)
    {
        if (observation.ObservationId == Guid.Empty || observation.Trace.PositionCount <= 0 ||
            !double.IsFinite(observation.Trace.MeanKld) || !double.IsFinite(observation.Perplexity) ||
            observation.Perplexity <= 0 || observation.ActualOffloadLayers != contract.ActualOffloadLayers ||
            !string.Equals(observation.Trace.CoordinatesSha256, contract.CoordinatesSha256, StringComparison.OrdinalIgnoreCase) ||
            observation.Trace.TraceSha256 is not { Length: 64 } || !observation.Trace.TraceSha256.All(Uri.IsHexDigit) ||
            observation.LogSha256 is not { Length: 64 } || !observation.LogSha256.All(Uri.IsHexDigit) ||
            (observation.StandaloneArtifactSha256 is string artifact &&
             (contract.Route != TensorGraphEvaluationRoute.FreshOrdinary ||
              artifact.Length != 64 || !artifact.All(Uri.IsHexDigit))))
            throw new InvalidDataException("Evaluation observation does not match its scientific identity.");
    }
}
