using System.Text.Json;
using System.Text.RegularExpressions;

namespace MagicQuant.Services;

internal sealed class StreamingPublication(IHubClient hub)
{
    private sealed class Journal
    {
        public required string Plan { get; init; }
        public required string Branch { get; init; }
        public required string Base { get; init; }
        public Dictionary<string,PublishedRow> Files { get; init; } = new();
        public string? IndexDigest { get; set; }
        public string? Published { get; set; }
    }

    internal static void Validate(PublicationPlan plan)
    {
        if (plan.UploadMode == "local") return;
        if (plan.UploadMode is not ("keep" or "stream") ||
            plan.HubTarget is not ("existing" or "new-private" or "new-public") ||
            !Regex.IsMatch(plan.Repository, @"\A[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*\z"))
            throw new ArgumentException("Use local, keep or stream with owner/repo and existing, new-private or new-public.");
    }

    internal static async Task<string> Prepare(PublicationPlan plan, ReleaseEntry[] rows, CancellationToken ct)
    {
        var preview = JsonSerializer.Deserialize<PublicationPlan>(JsonSerializer.Serialize(plan))!;
        preview.Output = Path.Combine(plan.Output, ".magicquant-preview", Guid.NewGuid().ToString("N"));
        await ReleaseWriter.Write(preview, rows, ct, preview: true);
        Console.WriteLine($"Review {Path.Combine(preview.Output, "README.md")} and the planned index and recipes. No GGUFs written.");
        return preview.Output;
    }

    internal static ReleaseEntry[] Builds(ReleaseEntry[] entries) =>
        entries.Where(x => x.Item.Action == "build").DistinctBy(x => x.Item.Name).ToArray();

    private static string Revision(string value) =>
        value.Length == 40 && value.All(Uri.IsHexDigit) ? value : throw new InvalidDataException("Invalid Hub revision.");

    internal async Task Publish(PublicationPlan plan, ReleaseEntry[] rows, CancellationToken ct,
        Func<ReleaseEntry,string,CancellationToken,Task<PublishedRow>>? builder = null)
    {
        Validate(plan);
        if (plan.UploadMode == "local") throw new InvalidOperationException();
        using var gate = ReleaseWriter.WriterLock(plan.Output);
        var repo = plan.Repository;
        var key = SelectionArchive.Hash(JsonSerializer.Serialize(new { plan, items = rows.Select(r => r.Item) }));
        var path = Path.Combine(plan.Output, ".magicquant-stream.json");
        if (new FileInfo(path).LinkTarget != null) throw new IOException("Linked publication journal.");
        Journal state;
        if (File.Exists(path))
        {
            state = JsonSerializer.Deserialize<Journal>(await File.ReadAllBytesAsync(path, ct))!;
            if (state.Plan != key || !Regex.IsMatch(state.Branch, "^mq-[a-f0-9]{32}$"))
                throw new InvalidDataException("This output belongs to another plan. Resume unchanged or use a fresh output.");
            if (state.Published != null) { Console.WriteLine($"Already published {repo} at {state.Published}"); return; }
        }
        else
        {
            if (File.Exists(Path.Combine(plan.Output, ReleaseWriter.Index)) || File.Exists(Path.Combine(plan.Output,"README.md")))
                throw new IOException("Use a fresh streaming output to preserve the previous release.");
            string initial = plan.HubTarget == "existing"
                ? await hub.Call(new { op = "existing", repo }, ct)
                : await hub.Call(new { op = "create", repo, @private = plan.HubTarget == "new-private" }, ct);
            state = new() { Plan = key, Branch = "mq-" + Guid.NewGuid().ToString("N"), Base = Revision(initial) };
            await BenchmarkEvidenceService.AtomicWriteAsync(path, state, ct);
        }

        var builds = Builds(rows);
        if (state.Files.Any(pair => !builds.Any(e => e.Item.Name == pair.Key &&
                e.Item.Id == pair.Value.Id && e.Item.Run == pair.Value.Run && pair.Value.Name == pair.Key &&
                pair.Value.BuiltBytes > 0 && pair.Value.ArtifactSha256 is { Length: 64 })))
            throw new InvalidDataException("Journal contains an unrelated or incomplete output.");
        string branch = state.Branch;
        var files = state.Files;
        string head = Revision(await hub.Call(new { op = "stage", repo, branch, @base = state.Base, files }, ct));
        string folder = plan.UploadMode == "stream" ? Path.Combine(plan.Output, "." + branch) : plan.Output;
        if (new DirectoryInfo(folder).LinkTarget != null) throw new IOException("Linked staging directory.");
        Directory.CreateDirectory(folder);
        Console.WriteLine($"Staging {repo}@{branch}. {files.Count}/{builds.Length} already verified.");
        foreach (var entry in builds)
        {
            ct.ThrowIfCancellationRequested();
            var name = entry.Item.Name;
            string file = Path.Combine(folder, name);
            if (!files.TryGetValue(name, out var built))
            {
                Console.WriteLine($"[{files.Count+1}/{builds.Length}] Construct or reuse {name}");
                // Never move or remove a pre-existing output. A private job folder
                // contains only the transient builds produced by this stream.
                var source = File.Exists(Path.Combine(plan.Output, name)) ? plan.Output : folder;
                if (builder == null && ReleaseWriter.Problem(entry, source) is string issue)
                    throw new IOException(issue);
                built = await (builder ?? ReleaseWriter.Build)(entry, source, ct);
                if (built.Name != name || built.ArtifactSha256 is not { Length: 64 } digest || !digest.All(Uri.IsHexDigit)
                    || built.BuiltBytes is null or <= 0 || new FileInfo(Path.Combine(source,name)).Length != built.BuiltBytes)
                    throw new InvalidDataException("Missing construction digest or incorrect length.");
                Console.WriteLine($"Uploading {name} via Xet to {branch}");
                head = Revision(await hub.Call(new { op = "upload", repo, branch, head, folder = source, row = built }, ct));
                files.Add(name, built);
                await BenchmarkEvidenceService.AtomicWriteAsync(path, state, ct);
                Console.WriteLine($"Remote SHA-256 and length verified at {head}.");
            }
            if (plan.UploadMode == "stream")
                await ReleaseWriter.RemoveVerifiedBuild(entry, folder, built, ct);
        }

        string index = Path.Combine(plan.Output, ReleaseWriter.Index);
        if (state.IndexDigest == null)
        {
            await ReleaseWriter.Write(plan, rows, ct, uploaded: files, lockHeld: true);
            state.IndexDigest = SelectionArchive.Digest(index);
            await BenchmarkEvidenceService.AtomicWriteAsync(path, state, ct);
        }
        if (SelectionArchive.Digest(index) != state.IndexDigest) throw new IOException("Local index changed.");
        var release = JsonSerializer.Deserialize<ReleaseIndex>(await File.ReadAllBytesAsync(index, ct))!;
        var metadata = new Dictionary<string,string> { [ReleaseWriter.Index] = ReleaseWriter.Index };
        void Include(string name, string digest)
        {
            if (!Regex.IsMatch(name, @"\Arecipes/[a-f0-9]{32}/(README\.md|[a-f0-9]{16}/[a-f0-9]{24}\.json)\z") ||
                SelectionArchive.Digest(Path.Combine(plan.Output, name)) != digest)
                throw new InvalidDataException("Changed release metadata.");
            metadata[name] = name;
        }
        Include(release.Card!, release.CardSha256!);
        metadata["README.md"] = release.Card!;
        foreach (var item in release.Items) Include(item.Manifest, item.Sha256);
        foreach (var (name, digest) in release.Assets ?? [])
        {
            if (!Regex.IsMatch(name, @"\Aassets/frontier-[a-f0-9]{20}-[a-f0-9]{20}\.png\z") ||
                release.Distribution?.Contains(name) != true || SelectionArchive.Digest(Path.Combine(plan.Output,name)) != digest)
                throw new InvalidDataException("Changed or unlisted publication chart.");
            metadata[name] = name;
        }
        state.Published = Revision(await hub.Call(new { op = "finish", repo, folder = plan.Output, @base = state.Base,
            files, head, index = ReleaseWriter.Index, metadata }, ct));
        await BenchmarkEvidenceService.AtomicWriteAsync(path, state, ct);
        Console.WriteLine($"Published https://huggingface.co/{repo}/tree/{state.Published}");
    }
}
