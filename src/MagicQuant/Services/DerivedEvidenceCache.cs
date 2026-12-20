using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Serialization;
using MQ.DB;

namespace MagicQuant.Services;

// Keys describe inputs, including the version of the derivation. Never store source bytes,
// signed download URLs, negative lookups or incomplete decisions.
internal static class DerivedEvidenceCache
{
    private sealed record Entry(string Key, string Payload, string Checksum);
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> Locks = new();
    private static readonly JsonSerializerOptions Options = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingDefault
    };

    internal static Task<T> GetAsync<T>(string stage, object inputs, Func<Task<T>> create, CancellationToken ct, Func<T, Task<bool>>? valid = null)
        where T : class => GetAtAsync(Cache.ModelMagicQuantDirectory, stage, inputs, create, ct, valid);

    internal static async Task<T> GetAtAsync<T>(string? root, string stage, object inputs, Func<Task<T>> create,
        CancellationToken ct, Func<T, Task<bool>>? valid = null) where T : class
    {
        if (string.IsNullOrWhiteSpace(root)) return await create();
        string key = BenchmarkEvidenceService.HashJson(new { stage, inputs });
        string path = Path.Combine(root, "DerivedEvidence", stage, key + ".json");
        var gate = Locks.GetOrAdd(path, _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(ct);
        try
        {
            if (File.Exists(path))
            {
                try
                {
                    var entry = JsonSerializer.Deserialize<Entry>(await File.ReadAllTextAsync(path, ct));
                    if (entry?.Key == key && entry.Payload != null &&
                        entry.Checksum == BenchmarkEvidenceService.HashJson(new { key, entry.Payload }) &&
                        JsonSerializer.Deserialize<T>(entry.Payload, Options) is { } hit && (valid == null || await valid(hit)))
                        return hit;
                }
                catch (JsonException) { }
                catch (FileNotFoundException) { }
            }
            T value = await create();
            string payload = JsonSerializer.Serialize(value, Options);
            await BenchmarkEvidenceService.AtomicWriteAsync(path, new Entry(key, payload,
                BenchmarkEvidenceService.HashJson(new { key, Payload = payload })), ct);
            return value;
        }
        finally { gate.Release(); }
    }
}
