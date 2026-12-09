using System.Security.Cryptography;
using MagicQuant.Services;
using Microsoft.Data.Sqlite;
using Xunit;

namespace MagicQuant.Tests;

public sealed class TensorInventoryStoreTests
{
    [Fact]
    public async Task Reopened_inventory_resolves_distinct_revisions_and_deduplicates_payload()
    {
        using var fixture = new Fixture();
        IndexedTensorSource source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        var second = fixture.Source("alternate.gguf");
        store.RegisterSource(source, "local-original");
        store.RegisterSource(second, "local-alternate");
        store.RegisterSource(source, "local-original");

        using var db = new SqliteConnection($"Data Source={fixture.Database}");
        db.Open();
        using var command = db.CreateCommand();
        command.CommandText = "SELECT count(*) FROM payload;";
        Assert.Equal(1L, command.ExecuteScalar());

        var locations = new TensorInventoryStore(fixture.Database).Locate(source.Sha256, "tensor");
        Assert.Equal(["local-alternate", "local-original"], locations.Select(l => l.Revision));
        await using var output = new MemoryStream();
        await locations[1].CopyVerifiedAsync(output);
        Assert.Equal(new byte[] { 5, 6 }, output.ToArray());
    }

    [Fact]
    public async Task Lookup_refuses_missing_and_same_stamp_corrupt_payloads()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        var location = Assert.Single(store.Locate(source.Sha256, "tensor"));
        await File.WriteAllBytesAsync(source.Path, [71, 71, 85, 70, 8, 9]);
        File.SetLastWriteTimeUtc(source.Path, source.LastWriteUtc);
        await Assert.ThrowsAsync<InvalidDataException>(() => location.CopyVerifiedAsync(Stream.Null));
        File.Delete(source.Path);
        await Assert.ThrowsAsync<InvalidDataException>(() => location.CopyVerifiedAsync(Stream.Null));
    }

    [Fact]
    public void Source_name_conflict_rolls_back_without_replacing_original_receipt()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        var conflict = source with { Tensors = [source.Tensors[0] with { Type = "F16" }] };

        Assert.Throws<InvalidDataException>(() => store.RegisterSource(conflict, "conflicting"));
        Assert.Equal("BF16", Assert.Single(store.Locate(source.Sha256, "tensor")).Tensor.Type);
    }

    [Fact]
    public async Task Concurrent_registration_publishes_one_complete_source()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        await Task.WhenAll(Enumerable.Range(0, 6).Select(_ => Task.Run(() =>
            new TensorInventoryStore(fixture.Database).RegisterSource(source, "local"))));
        Assert.Single(new TensorInventoryStore(fixture.Database).Locate(source.Sha256, "tensor"));
    }

    [Fact]
    public void Invalid_extent_rolls_back_the_whole_publication()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        var invalid = source with { Tensors = [source.Tensors[0], source.Tensors[0] with { Name = "invalid", Offset = 0 }] };
        Assert.Throws<SqliteException>(() => store.RegisterSource(invalid, "failed"));
        Assert.Empty(store.Locate(source.Sha256, "tensor"));
        store.RegisterSource(source, "valid");
        Assert.Single(store.Locate(source.Sha256, "tensor"));
    }

    [Fact]
    public void Rejects_unrelated_existing_database()
    {
        using var fixture = new Fixture();
        using (var db = new SqliteConnection($"Data Source={fixture.Database}"))
        {
            db.Open();
            using var command = db.CreateCommand();
            command.CommandText = "CREATE TABLE campaign_state (id INTEGER);";
            command.ExecuteNonQuery();
        }

        Assert.Throws<InvalidDataException>(() => new TensorInventoryStore(fixture.Database));
    }

    private sealed class Fixture : IDisposable
    {
        private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory("mq-tensor-db-");
        public string Database => Path.Combine(_directory.FullName, "inventory.db");

        public IndexedTensorSource Source(string filename)
        {
            string path = Path.Combine(_directory.FullName, filename);
            byte[] data = [71, 71, 85, 70, 5, 6];
            File.WriteAllBytes(path, data);
            return new(path, data.Length, File.GetLastWriteTimeUtc(path), Hash(data), Hash(data[..4]),
                [new("tensor", "BF16", "1", 4, 2, Hash(data[4..]))]);
        }

        private static string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));

        public void Dispose()
        {
            SqliteConnection.ClearAllPools();
            _directory.Delete(recursive: true);
        }
    }
}
