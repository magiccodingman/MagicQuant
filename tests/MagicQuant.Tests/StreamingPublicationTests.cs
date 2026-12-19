using System.Text.Json;
using MagicQuant.Services;
using Xunit;

namespace MagicQuant.Tests;

public sealed class StreamingPublicationTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("mq-stream-").FullName;
    public void Dispose() => Directory.Delete(root, true);

    private async Task<PublicationPlan> Plan()
    {
        var snapshot = Path.Combine(root, "test.json");
        await SelectionArchive.Save(snapshot, PublicationTests.Example("one") with { Measurements=[new ChartSample("map","id",SelectionArchive.Hash("ref"),"corpus","evaluator","contract",512,.01,"UD","Q4_K_M",true)] }, default);
        var plan = PublicationPlan.Create([snapshot], Path.Combine(root, "out"), root);
        Assert.Equal("local", plan.UploadMode);
        plan.UploadMode = "stream";
        plan.Repository = "owner/model";
        plan.HubTarget = "new-private";
        string path = Path.Combine(root, "plan.toml");
        plan.Save(path);
        return PublicationPlan.Read(path);
    }

    private sealed class Remote : IHubClient
    {
        public List<string> Calls = [];
        public string? Fail;
        public bool Tamper;
        public Task<string> Call(object request, CancellationToken ct)
        {
            var q = JsonSerializer.SerializeToElement(request);
            var op = q.GetProperty("op").GetString()!;
            Calls.Add(op);
            if (op == "create") Assert.True(q.GetProperty("private").GetBoolean());
            if (op == "upload")
            {
                var file = Path.Combine(q.GetProperty("folder").GetString()!,q.GetProperty("row").GetProperty("Name").GetString()!);
                Assert.True(File.Exists(file));
                if (Tamper) File.AppendAllText(file, "changed");
            }
            if (op == "finish")
            {
                var metadata = q.GetProperty("metadata");
                Assert.True(metadata.TryGetProperty("README.md", out _));
                Assert.Contains(metadata.EnumerateObject(), p => p.Name.StartsWith("assets/frontier-") && p.Name.EndsWith(".png"));
                Assert.True(metadata.TryGetProperty(ReleaseWriter.Index, out _));
                Assert.DoesNotContain(metadata.EnumerateObject(), p => p.Name.StartsWith('.') || p.Name.EndsWith(".gguf"));
            }
            if (op == Fail) throw new IOException(op);
            return Task.FromResult(new string('a',40));
        }
    }

    private int writes;
    private async Task<PublishedRow> Fixture(ReleaseEntry e, string output, CancellationToken ct)
    {
        var file = Path.Combine(output, e.Item.Name);
        if (File.Exists(file)) return await ReleaseWriter.Build(e,output,ct);
        if (Path.GetFileName(output).StartsWith(".mq-")) Assert.Empty(Directory.GetFiles(output,"*.gguf"));
        writes++;
        await File.WriteAllTextAsync(file, "small synthetic test buffer", ct);
        var row = e.Item with { BuiltBytes = new FileInfo(file).Length, ArtifactSha256 = SelectionArchive.Digest(file) };
        await File.WriteAllTextAsync(file + ".mq.json", JsonSerializer.Serialize(new
        {
            Row = row, e.Input.Row.Map, e.Input.Row.Header, Stamp = File.GetLastWriteTimeUtc(file).Ticks,
            LinuxStamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(file, ct), e.Input.Run.Source
        }),ct);
        return row;
    }

    [Fact]
    public async Task Preview_contains_the_publication_metadata_without_builds_or_network()
    {
        var plan = await Plan();
        var path = await StreamingPublication.Prepare(plan, ReleaseNames.Assign(plan), default);
        var card = File.ReadAllText(Path.Combine(path, "README.md"));
        Assert.Contains("Preview only", card);
        Assert.DoesNotContain("Planned", card);
        Assert.Contains("https://sayou.biz/support",card);
        var index = JsonSerializer.Deserialize<ReleaseIndex>(File.ReadAllText(Path.Combine(path, ReleaseWriter.Index)))!;
        Assert.All(index.Items, i => Assert.True(File.Exists(Path.Combine(path, i.Manifest))));
        Assert.Empty(Directory.GetFiles(path, "*.gguf", SearchOption.AllDirectories));
        Assert.False(File.Exists(Path.Combine(plan.Output, ReleaseWriter.Index)));
    }

    [Theory]
    [InlineData("upload")]
    [InlineData("finish")]
    public async Task Restart_reuses_verified_commits_and_unconfirmed_local_files(string failed)
    {
        var plan = await Plan();
        var rows = ReleaseNames.Assign(plan);
        var remote = new Remote { Fail = failed };
        var stream = new StreamingPublication(remote);
        await Assert.ThrowsAsync<IOException>(() => stream.Publish(plan,rows,default,Fixture));
        Assert.Equal(failed == "upload" ? 1 : 0, Directory.GetFiles(plan.Output,"*.gguf", SearchOption.AllDirectories).Length);
        remote.Fail = null;
        await stream.Publish(plan, rows, default, Fixture);
        Assert.Equal(2, writes);
        Assert.Equal(failed == "upload" ? 3 : 2, remote.Calls.Count(x=>x=="upload"));
        Assert.Single(remote.Calls, x => x == "create");
        Assert.Empty(Directory.GetFiles(plan.Output,"*.gguf", SearchOption.AllDirectories));
        int calls = remote.Calls.Count;
        await stream.Publish(plan, rows, default, Fixture);
        Assert.Equal(calls, remote.Calls.Count);
        plan.Title = "different";
        await Assert.ThrowsAsync<InvalidDataException>(() => stream.Publish(plan,rows,default,Fixture));
    }

    [Fact]
    public async Task Changed_output_is_preserved_and_stops_cleanup()
    {
        var plan = await Plan();
        var remote = new Remote { Tamper = true };
        await Assert.ThrowsAsync<IOException>(() => new StreamingPublication(remote).Publish(plan, ReleaseNames.Assign(plan),default,Fixture));
        Assert.Single(Directory.GetFiles(plan.Output,"*.gguf",SearchOption.AllDirectories));
        Assert.DoesNotContain("finish", remote.Calls);
    }

    [Fact]
    public async Task Stream_preserves_preexisting_build_and_skips_links_recipes_and_exclusions()
    {
        var plan = await Plan();
        plan.Runs[0].Provider = "link";
        var rows = ReleaseNames.Assign(plan);
        var entry = Assert.Single(StreamingPublication.Builds(rows));
        Directory.CreateDirectory(plan.Output);
        await Fixture(entry, plan.Output, default);
        var remote = new Remote();
        await new StreamingPublication(remote).Publish(plan, rows, default, Fixture);
        Assert.Single(remote.Calls, x => x == "upload");
        Assert.True(File.Exists(Path.Combine(plan.Output,entry.Item.Name)));
        Assert.Equal(1,writes);
    }

    [Fact]
    public async Task Excluded_entries_are_not_uploaded()
    {
        var plan = await Plan();
        plan.Runs[0].Provider = "exclude";
        var rows = ReleaseNames.Assign(plan);
        var remote = new Remote();
        await new StreamingPublication(remote).Publish(plan,rows,default,Fixture);
        Assert.Single(remote.Calls, x => x == "upload");
        var index = JsonSerializer.Deserialize<ReleaseIndex>(File.ReadAllText(Path.Combine(plan.Output,ReleaseWriter.Index)))!;
        Assert.DoesNotContain(index.Items, i => i.Action == "exclude");
    }

    [Fact]
    public async Task Keep_mode_retains_files_and_leaves_unrelated_data_alone()
    {
        var plan = await Plan();
        plan.UploadMode = "keep";
        plan.HubTarget = "existing";
        Directory.CreateDirectory(plan.Output);
        var other = Path.Combine(plan.Output,"private.txt");
        File.WriteAllText(other,"preserve");
        var remote = new Remote();
        await new StreamingPublication(remote).Publish(plan, ReleaseNames.Assign(plan),default,Fixture);
        Assert.Equal(2,Directory.GetFiles(plan.Output,"*.gguf").Length);
        Assert.Equal("preserve", File.ReadAllText(other));
        Assert.DoesNotContain("create", remote.Calls);
    }
}
