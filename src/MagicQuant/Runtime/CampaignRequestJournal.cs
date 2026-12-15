using System.Text.Json;

namespace MagicQuant.Runtime;

/// <summary>Recover requested configuration identities independently of the periodic metric snapshots.</summary>
internal sealed class CampaignRequestJournal(string directory, string run, DateTimeOffset started)
{
    private readonly Dictionary<string, string> _requests = new(StringComparer.Ordinal);
    private readonly HashSet<string> _committed = new(StringComparer.Ordinal);
    private readonly HashSet<string> _fresh = new(StringComparer.Ordinal);
    private string? _inputIdentity;

    internal void Bind(string identity)
    {
        _inputIdentity = identity;
        foreach (string path in Directory.EnumerateFiles(directory, $"{identity}.*.requests.jsonl")
                     .Order(StringComparer.Ordinal))
        {
            foreach (string line in File.ReadLines(path))
            {
                Entry? entry;
                try { entry = JsonSerializer.Deserialize<Entry>(line); }
                catch (JsonException) { continue; } // A process can die while appending the last record.
                if (entry != null)
                    Apply(entry);
            }
        }
    }

    internal void Issue(string[] requests) => Append(new Entry("issued", requests));
    internal void Finish(string request, string state) => Append(new Entry(state, [request]));
    internal void Commit(string identity, bool fresh) => Append(new Entry(fresh ? "fresh-evidence" : "evidence", [identity]));

    internal void RestoreCommit(string evidence, string request, bool fresh)
    {
        Apply(new Entry(fresh ? "fresh-evidence" : "evidence", [evidence]));
        if (!string.IsNullOrEmpty(request))
            Apply(new Entry("Completed", [request]));
    }

    internal void MergeEvidence(HashSet<string> committed, HashSet<string> fresh)
    {
        committed.UnionWith(_committed);
        fresh.UnionWith(_fresh);
    }

    internal object Snapshot() => new
    {
        distinctRequests = _requests.Count,
        pendingRequests = _requests.Where(pair => pair.Value == "issued").Select(pair => pair.Key).Order(StringComparer.Ordinal),
        requestOutcomes = _requests.Values.GroupBy(value => value).ToDictionary(group => group.Key, group => group.Count()),
        distinctCommittedEvidence = _committed.Count,
        distinctFreshEvidence = _fresh.Count,
        distinctReusedOnlyEvidence = _committed.Count - _fresh.Count,
    };

    private void Append(Entry entry)
    {
        if (_inputIdentity == null)
            return;
        string path = Path.Combine(directory, $"{_inputIdentity}.{started.UtcTicks:D19}.{run}.requests.jsonl");
        using (var stream = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.Read))
        {
            JsonSerializer.Serialize(stream, entry);
            stream.WriteByte((byte)'\n');
            stream.Flush(flushToDisk: true);
        }
        Apply(entry);
    }

    private void Apply(Entry entry)
    {
        foreach (string identity in entry.Identities)
        {
            if (entry.State is "fresh-evidence" or "evidence")
            {
                _committed.Add(identity);
                if (entry.State == "fresh-evidence")
                    _fresh.Add(identity);
            }
            else if (!_requests.TryGetValue(identity, out string? current) || Priority(entry.State) >= Priority(current))
            {
                _requests[identity] = entry.State;
            }
        }
    }

    // Successful completion survives later reuse, retries and failure to regenerate.
    private static int Priority(string state) => state switch
    {
        "Completed" => 3,
        "Skipped" or "Deduplicated" => 2,
        _ => 0,
    };

    internal sealed record Entry(string State, string[] Identities);
}
