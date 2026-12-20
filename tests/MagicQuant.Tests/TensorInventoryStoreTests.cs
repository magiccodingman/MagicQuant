using System.Security.Cryptography;
using MagicQuant.Configuration;
using MagicQuant.Helpers;
using MagicQuant.Services;
using MQ.DB;
using Microsoft.Data.Sqlite;
using Xunit;

namespace MagicQuant.Tests;

public sealed class TensorInventoryStoreTests
{
    [Fact]
    public async Task Changed_pack_stamp_is_recovered_once_but_corruption_is_rejected()
    {
        if (!OperatingSystem.IsLinux()) return;
        using var fixture = new Fixture();
        var source = fixture.Source("pack.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "durable-encoded:test", "prior-stamp");
        var location = store.Locate(source.Sha256, "tensor").Single();
        var stamp = LinuxEvidenceFileStamp.Read(source.Path)!;
        Assert.True(await store.VerifyPackLocationAsync(location, stamp, default));
        var reopened = new TensorInventoryStore(fixture.Database);
        Assert.True(reopened.IsVerifiedLocation(source.Path, stamp, source.Sha256));
        await File.WriteAllBytesAsync(source.Path, [71, 71, 85, 70, 4, 6]);
        File.SetLastWriteTimeUtc(source.Path, source.LastWriteUtc);
        var changed = LinuxEvidenceFileStamp.Read(source.Path)!;
        Assert.NotEqual(stamp, changed);
        await Assert.ThrowsAsync<InvalidDataException>(() => reopened.VerifyPackLocationAsync(location, changed, default));
        Assert.False(reopened.IsVerifiedLocation(source.Path, changed, source.Sha256));
    }

    [Fact]
    public void Retained_output_lookup_filters_by_verified_location_and_size()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("exact.gguf");
        var other = fixture.Source("unverified.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "exact control", "verified inode");
        store.RegisterSource(other, "unverified control");

        Assert.Equal(new[] { source.Path }, store.FindVerifiedPaths(source.Length));
        Assert.Empty(store.FindVerifiedPaths(source.Length + 1));
    }

    [Fact]
    public void Source_length_survives_loss_of_the_live_artifact()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("ordinary.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        Assert.Null(store.FindSourceLength(source.Sha256));
        store.RegisterSource(source, "attested ordinary control");
        File.Delete(source.Path);
        Assert.Equal(source.Length, store.FindSourceLength(source.Sha256));
    }

    [Fact]
    public void Backup_preserves_legacy_schema_and_refuses_overwriting()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        new TensorInventoryStore(fixture.Database).RegisterSource(source, "original");
        using var original = new SqliteConnection($"Data Source={fixture.Database};Pooling=False");
        original.Open();
        using (var command = original.CreateCommand())
        {
            command.CommandText = "DROP TABLE verified_file; PRAGMA user_version=4;";
            command.ExecuteNonQuery();
        }

        string destination = fixture.Database + ".rollback";
        TensorInventoryStore.Backup(fixture.Database, destination, default);
        using var copy = new SqliteConnection($"Data Source={destination};Mode=ReadOnly;Pooling=False");
        copy.Open();
        foreach (var connection in new[] { original, copy })
        {
            using var command = connection.CreateCommand();
            command.CommandText = "PRAGMA user_version;";
            Assert.Equal(4L, command.ExecuteScalar());
            command.CommandText = "SELECT count(*) FROM payload;";
            Assert.Equal(1L, command.ExecuteScalar());
        }
        Assert.Throws<IOException>(() => TensorInventoryStore.Backup(fixture.Database, destination, default));
    }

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
    public async Task Linux_verified_source_reopens_without_accepting_modified_payload_with_restored_mtime()
    {
        if (!OperatingSystem.IsLinux())
            return;
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        string stamp = Assert.IsType<string>(await BenchmarkEvidenceService.ReadLinuxFileStampAsync(source.Path, default));
        new TensorInventoryStore(fixture.Database).RegisterSource(source, "original", stamp);

        var store = new TensorInventoryStore(fixture.Database);
        var retained = Assert.IsType<IndexedTensorSource>(store.ReadVerifiedSource(source.Path, stamp));
        Assert.Equal(source.Sha256, retained.Sha256);
        Assert.Equal(source.Tensors, retained.Tensors);

        await File.WriteAllBytesAsync(source.Path, [71, 71, 85, 70, 7, 8]);
        File.SetLastWriteTimeUtc(source.Path, source.LastWriteUtc);
        string changed = Assert.IsType<string>(await BenchmarkEvidenceService.ReadLinuxFileStampAsync(source.Path, default));
        Assert.NotEqual(stamp, changed);
        Assert.Null(store.ReadVerifiedSource(source.Path, changed));
    }

    [Fact]
    public async Task Benchmark_authority_uses_only_an_unchanged_indexed_source()
    {
        if (!OperatingSystem.IsLinux())
            return;

        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        string root = Path.GetDirectoryName(fixture.Database)!;
        string stamp = Assert.IsType<string>(await BenchmarkEvidenceService.ReadLinuxFileStampAsync(source.Path, default));
        new TensorInventoryStore(Path.Combine(root, "tensor-inventory.sqlite")).RegisterSource(source, "original", stamp);
        var previous = Config.Current;
        var config = MagicQuantYamlConfig.CreateDefault();
        config.Source.TensorInventoryDirectory = root;
        Config.Load(config);
        try
        {
            Assert.Equal(source.Sha256, await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(source.Path, default));
            byte[] replacement = [71, 71, 85, 70, 7, 8];
            await File.WriteAllBytesAsync(source.Path, replacement);
            File.SetLastWriteTimeUtc(source.Path, source.LastWriteUtc);
            string expected = Convert.ToHexStringLower(SHA256.HashData(replacement));
            Assert.NotEqual(source.Sha256, expected);
            Assert.Equal(expected, await BenchmarkEvidenceService.HashConfiguredAuthoritativeSourceAsync(source.Path, default));
        }
        finally
        {
            Config.Load(previous);
        }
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

    [Fact]
    public void Version_one_migration_preserves_source_receipts()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        new TensorInventoryStore(fixture.Database).RegisterSource(source, "local");
        using (var db = new SqliteConnection($"Data Source={fixture.Database}"))
        {
            db.Open();
            using var command = db.CreateCommand();
            command.CommandText = "DROP TABLE verified_file; DROP TABLE graph_observation; DROP TABLE graph_evaluation; DROP TABLE recipe_tensor; DROP TABLE recipe; DROP TABLE encoding; PRAGMA user_version = 1;";
            command.ExecuteNonQuery();
        }
        var reopened = new TensorInventoryStore(fixture.Database);
        Assert.Single(reopened.Locate(source.Sha256, "tensor"));
        var request = Request(source);
        reopened.RegisterEncoding(request, source.Sha256, "tensor");
        Assert.Single(reopened.FindEncoding(request));
    }

    [Fact]
    public void Encoder_and_imatrix_are_independent_identity_inputs()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        var request = Request(source);
        store.RegisterEncoding(request, source.Sha256, "tensor");

        Assert.Single(store.FindEncoding(request));
        Assert.Empty(store.FindEncoding(request with { EncoderSha256 = new string('f', 64) }));
        Assert.Empty(store.FindEncoding(request with { ImatrixSha256 = new string('a', 64) }));
        Assert.Empty(store.FindEncoding(request with { OptionsSha256 = new string('b', 64) }));
        Assert.Throws<InvalidDataException>(() =>
            store.RegisterEncoding(request with { SourceRevision = "unregistered" }, source.Sha256, "tensor"));
        Assert.Throws<InvalidDataException>(() =>
            store.RegisterEncoding(request with { TargetType = "Q8_0" }, source.Sha256, "tensor"));
    }

    [Fact]
    public void Pack_encoding_contracts_publish_together_after_validation()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        var first = Request(source);
        var second = first with { OptionsSha256 = new string('f', 64) };

        Assert.Throws<InvalidDataException>(() => store.RegisterEncodings(source.Sha256,
            [(first, "tensor"), (second, "missing")]));
        Assert.Empty(store.FindEncoding(first));
        Assert.Empty(store.FindEncoding(second));

        store.RegisterEncodings(source.Sha256, [(first, "tensor"), (second, "tensor")]);
        Assert.Single(store.FindEncoding(first));
        Assert.Single(store.FindEncoding(second));
    }

    [Fact]
    public void Same_request_with_different_bytes_is_rejected_and_original_retained()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var divergent = fixture.Source("different.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        store.RegisterSource(divergent, "local");
        var request = Request(source);
        store.RegisterEncoding(request, source.Sha256, "tensor");
        Assert.Throws<InvalidDataException>(() => store.RegisterEncoding(request, divergent.Sha256, "tensor"));
        Assert.Equal(source.Sha256, Assert.Single(store.FindEncoding(request)).SourceSha256);
    }

    [Fact]
    public void Coupled_dependencies_are_canonical_and_require_exact_payload_receipt()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var request = Request(source);
        TensorEncodingDependency one = new("a", new string('a', 64));
        TensorEncodingDependency two = new("z", new string('b', 64));
        Assert.Equal((request with { Dependencies = [one, two] }).Identify(),
                     (request with { Dependencies = [two, one] }).Identify());
        Assert.Throws<ArgumentException>(() => (request with { Dependencies = [one, one] }).Identify());
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        Assert.Throws<InvalidDataException>(() =>
            store.RegisterEncoding(request with { Dependencies = [one] }, source.Sha256, "tensor"));
        var exact = request with { Dependencies = [new("tensor", source.Tensors[0].Sha256)] };
        store.RegisterEncoding(exact, source.Sha256, "tensor");
        Assert.Single(store.FindEncoding(exact));
    }

    [Fact]
    public void Recipe_reuses_effective_payload_identity_and_reopens_changed_map()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var donor = fixture.Source("donor.gguf", [7, 8]);
        var duplicate = fixture.Source("duplicate.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        foreach (var artifact in new[] { source, donor, duplicate })
            store.RegisterSource(artifact, "local");
        var overrides = new Dictionary<string, string> { ["tensor"] = duplicate.Sha256 };
        var untouched = store.ComposeRecipe(source.Sha256, new Dictionary<string, string>(), new HashSet<string>());
        var noChange = store.ComposeRecipe(source.Sha256, overrides, new HashSet<string> { "tensor" });
        Assert.Equal(untouched.Sha256, noChange.Sha256);
        overrides["tensor"] = donor.Sha256;
        var changed = store.ComposeRecipe(source.Sha256, overrides, new HashSet<string>());
        Assert.NotEqual(untouched.Sha256, changed.Sha256);
        var receipt = new TensorInventoryStore(fixture.Database).ReadRecipe(changed.Sha256);
        var tensor = Assert.Single(receipt!.Entries);
        Assert.Equal(donor.Sha256, tensor.BackingSourceSha256);
        Assert.Equal(donor.Tensors[0].Sha256, tensor.PayloadSha256);
    }

    [Fact]
    public void Recipe_rejects_protected_unknown_and_shape_mismatched_tensors()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var donor = fixture.Source("donor.gguf", [7, 8]);
        var different = fixture.Source("other.gguf", [9, 8]);
        different = different with { Tensors = [different.Tensors[0] with { Shape = "1,1" }] };
        var store = new TensorInventoryStore(fixture.Database);
        foreach (var artifact in new[] { source, donor, different })
            store.RegisterSource(artifact, "local");

        Assert.Throws<InvalidDataException>(() => store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = donor.Sha256 }, new HashSet<string> { "tensor" }));
        Assert.Throws<InvalidDataException>(() => store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["missing"] = donor.Sha256 }, new HashSet<string>()));
        Assert.Throws<InvalidDataException>(() => store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = different.Sha256 }, new HashSet<string>()));
    }

    [Fact]
    public async Task Exact_alternate_location_supplies_tensor_after_the_original_is_removed()
    {
        using var fixture = new Fixture();
        var original = fixture.Source("original.gguf");
        var alternate = fixture.Source("alternate.gguf", headerMarker: 72);
        var different = fixture.Source("different.gguf", [7, 5]);
        var store = new TensorInventoryStore(fixture.Database);
        foreach (var source in new[] { original, alternate, different })
            store.RegisterSource(source, "local");
        var item = original.Tensors[0];
        var selection = new TensorRecipeEntry(item.Name, original.Sha256, item.Type, item.Shape, item.Length, item.Sha256);
        var encoding = Request(original);
        store.RegisterEncoding(encoding, original.Sha256, item.Name);
        File.Delete(original.Path);
        var locations = store.LocatePayload(selection);
        Assert.Equal(2, locations.Count);
        Assert.Equal(original.Path, locations[0].Path);
        var replacement = Assert.Single(locations, location => File.Exists(location.Path));
        Assert.Equal(alternate.Path, replacement.Path);
        Assert.Equal(locations, store.FindEncoding(encoding));
        var incompatible = encoding with { OptionsSha256 = new string('b', 64) };
        var batch = store.FindEncodingBatch([encoding, incompatible]);
        Assert.Equal(locations, batch[encoding]);
        Assert.Empty(batch[incompatible]);
        await using var copied = new MemoryStream();
        await replacement.CopyVerifiedAsync(copied);
        Assert.Equal(new byte[] { 5, 6 }, copied.ToArray());
    }

    [Fact]
    public async Task Selected_descriptor_pins_executable_and_requires_exact_loader_override_receipts()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var donor = fixture.Source("donor.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        store.RegisterSource(donor, "local");
        var recipe = store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = donor.Sha256 }, new HashSet<string>());
        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default);
        var cmd = new MagicQuant.Runtime.NativeCommand(source.Path, ["-m", source.Path, "--kl-divergence"]);
        var selection = Path.Combine(Path.GetDirectoryName(source.Path)!, "selected.tsv");
        Assert.Throws<InvalidDataException>(() => load.VerifySuccessfulLoaderLog("no overrides"));
        string receipt = $"I llama_model_loader: tensor 'tensor' overridden by {donor.Path}";
        load.VerifySuccessfulLoaderLog(receipt);
        load.VerifySuccessfulLoaderLog(receipt + "\n" + receipt);
        Assert.Throws<InvalidDataException>(() => load.VerifySuccessfulLoaderLog(receipt + "\n" +
            "I llama_model_loader: tensor 'tensor' overridden by unexpected.gguf"));
        await Assert.ThrowsAsync<InvalidDataException>(() => load.BindAsync(cmd, new string('0', 64), selection,
            new Dictionary<string, string>(), default));
        var bound = await load.BindAsync(cmd, source.Sha256, selection,
            new Dictionary<string, string> { ["MQ_EVAL_REBUILD_CONTEXT"] = "1" }, default);
        Assert.DoesNotContain("MQ_EVAL_REBUILD_CONTEXT", bound.Environment.Keys);
        Assert.Equal("selected", bound.Environment["MQ_GRAFT_PREFETCH"]);
        Assert.Equal(["-m", source.Path, "--kl-divergence", "--shard", donor.Path], bound.ArgumentList);
        Assert.Equal($"tensor\t0{Environment.NewLine}", await File.ReadAllTextAsync(selection));
    }

    [Fact]
    public async Task Attested_native_size_prepares_selected_recipe_without_a_layout_subprocess()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("primary.gguf");
        var donor = fixture.Source("attested-ordinary.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "primary");
        store.RegisterSource(donor, "attested-ordinary");
        var recipe = store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = donor.Sha256 }, new HashSet<string>());
        string directory = Path.GetDirectoryName(source.Path)!;
        var builder = new VerifiedTensorGraphBuilder(
            new MagicQuant.Helpers.PythonManager(Path.Combine(directory, "no-runtime")), store, source, directory);
        var construction = new QualifiedGraphConstruction(source.Sha256, new string('a', 64),
            donor.Sha256, new string('b', 64));

        var prepared = await builder.PrepareSelectedAsync(recipe, directory, default, construction);

        Assert.Equal(donor.Length, prepared.Layout.SerializedBytes);
        Assert.Equal(donor.Tensors.Single().Length, prepared.Layout.TensorPayloadBytes);
        Assert.Equal(recipe.Sha256, prepared.Load.RecipeSha256);
    }

    [Fact]
    public async Task Selected_primary_requires_an_exact_file_even_if_payload_edit_preserves_mtime()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("primary.gguf");
        var donor = fixture.Source("donor.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "legacy-primary");
        store.RegisterSource(donor, "donor");
        var recipe = store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = donor.Sha256 }, new HashSet<string>());
        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default);
        if (OperatingSystem.IsLinux())
        {
            string stamp = Assert.IsType<string>(await BenchmarkEvidenceService.ReadLinuxFileStampAsync(source.Path, default));
            Assert.True(store.IsVerifiedLocation(source.Path, stamp, source.Sha256));
        }

        await File.WriteAllBytesAsync(source.Path, [71, 71, 85, 70, 7, 8]);
        File.SetLastWriteTimeUtc(source.Path, source.LastWriteUtc);
        await Assert.ThrowsAsync<InvalidDataException>(() => load.VerifyBackingAsync(default));
        await Assert.ThrowsAsync<InvalidDataException>(() =>
            SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default));
    }

    [Fact]
    public async Task Selected_receipt_rejects_payload_edit_to_a_stamped_donor_even_if_mtime_is_restored()
    {
        if (!OperatingSystem.IsLinux())
            return;
        using var fixture = new Fixture();
        var source = fixture.Source("primary.gguf");
        var donor = fixture.Source("donor.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        string stamp = Assert.IsType<string>(await BenchmarkEvidenceService.ReadLinuxFileStampAsync(donor.Path, default));
        store.RegisterSource(source, "primary");
        store.RegisterSource(donor, "attested-pack", stamp);
        var recipe = store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = donor.Sha256 }, new HashSet<string>());
        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default);
        await load.VerifyBackingAsync(default);

        await File.WriteAllBytesAsync(donor.Path, [71, 71, 85, 70, 1, 2]);
        File.SetLastWriteTimeUtc(donor.Path, donor.LastWriteUtc);

        var command = new MagicQuant.Runtime.NativeCommand(source.Path, ["-m", source.Path, "--kl-divergence"]);
        string selection = Path.Combine(Path.GetDirectoryName(source.Path)!, "selection.tsv");
        await Assert.ThrowsAsync<InvalidDataException>(() => load.BindAsync(command, source.Sha256, selection,
            new Dictionary<string, string>(), default));
        await Assert.ThrowsAsync<InvalidDataException>(() => load.VerifyBackingAsync(default));
    }

    [Fact]
    public async Task Selected_receipt_rejects_changed_donor_directory_even_with_unchanged_payload_and_stamp()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("primary.gguf");
        var donor = fixture.Source("donor.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "primary");
        store.RegisterSource(donor, "donor");
        var recipe = store.ComposeRecipe(source.Sha256,
            new Dictionary<string, string> { ["tensor"] = donor.Sha256 }, new HashSet<string>());
        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default);

        await File.WriteAllBytesAsync(donor.Path, [72, 71, 85, 70, 7, 8]);
        File.SetLastWriteTimeUtc(donor.Path, donor.LastWriteUtc);

        await Assert.Single(store.Locate(donor.Sha256, "tensor")).CopyVerifiedAsync(Stream.Null);
        await Assert.ThrowsAsync<InvalidDataException>(() => load.VerifyBackingAsync(default));
        await Assert.ThrowsAsync<InvalidDataException>(() =>
            SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default));
    }

    [Fact]
    public async Task Selected_load_prefers_an_exact_generated_pack_without_changing_recipe_identity()
    {
        using var fixture = new Fixture();
        var primary = fixture.Source("primary.gguf");
        var standalone = fixture.Source("standalone.gguf", [7, 8]);
        var pack = fixture.Source("pack.gguf", [7, 8], headerMarker: 72);
        var wrong = fixture.Source("wrong.gguf", [8, 7], headerMarker: 72);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(primary, "primary");
        store.RegisterSource(standalone, "standalone");
        store.RegisterSource(pack, "pack");
        store.RegisterSource(wrong, "wrong");
        var recipe = store.ComposeRecipe(primary.Sha256,
            new Dictionary<string, string> { ["tensor"] = standalone.Sha256 }, new HashSet<string>());

        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default,
            new Dictionary<string, string> { ["tensor"] = pack.Sha256 });
        load.VerifySuccessfulLoaderLog($"I llama_model_loader: tensor 'tensor' overridden by {pack.Path}");
        Assert.Equal(recipe.Sha256, load.RecipeSha256);

        var fallback = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default,
            new Dictionary<string, string> { ["tensor"] = wrong.Sha256 });
        fallback.VerifySuccessfulLoaderLog($"I llama_model_loader: tensor 'tensor' overridden by {standalone.Path}");
    }

    [Fact]
    public async Task Selected_receipt_recovers_from_a_corrupt_donor_with_a_verified_alias()
    {
        using var fixture = new Fixture();
        var primary = fixture.Source("primary.gguf");
        var corrupt = fixture.Source("a-donor.gguf", [7, 8]);
        var alternate = fixture.Source("b-donor.gguf", [7, 8]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(primary, "primary");
        store.RegisterSource(corrupt, "donor");
        store.RegisterSource(alternate, "alias");
        var recipe = store.ComposeRecipe(primary.Sha256,
            new Dictionary<string, string> { ["tensor"] = corrupt.Sha256 }, new HashSet<string>());
        await File.WriteAllBytesAsync(corrupt.Path, [72, 71, 85, 70, 7, 8]);
        File.SetLastWriteTimeUtc(corrupt.Path, corrupt.LastWriteUtc);

        var load = await SelectedTensorGraphLoad.PrepareAsync(store, recipe.Sha256, default);
        load.VerifySuccessfulLoaderLog($"I llama_model_loader: tensor 'tensor' overridden by {alternate.Path}");
        await load.VerifyBackingAsync(default);
        var entry = Assert.Single(recipe.Entries);
        var donors = store.LocateRecipeDonors(recipe);
        Assert.Equal(store.LocatePayload(entry), donors[entry.TensorName].ToArray());
        var resolved = await TensorRecipeExporter.ResolveAlternateAsync(store,
            donors[entry.TensorName], [], default);
        Assert.Equal(alternate.Path, resolved?.Path);

        File.Delete(alternate.Path);
        File.Delete(corrupt.Path);
        string output = primary.Path + ".missing.gguf";
        var failure = await Assert.ThrowsAsync<InvalidDataException>(() =>
            new TensorRecipeExporter(null!, store).ExportAsync(recipe.Sha256, output,
                Path.GetDirectoryName(output)!, default, scratchWriterHeld: true));
        Assert.Contains(recipe.Sha256, failure.Message);
        Assert.Contains(entry.TensorName, failure.Message);
        Assert.Contains(entry.PayloadSha256, failure.Message);
        Assert.Contains(entry.BackingSourceSha256, failure.Message);
        Assert.False(File.Exists(output));
    }

    [Fact]
    public async Task Selected_observation_reuse_requires_an_exact_log_and_excludes_intentional_repeats()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        var recipe = store.ComposeRecipe(source.Sha256, new Dictionary<string, string>(), new HashSet<string>());
        string sha = new('a', 64);
        var contract = new TensorGraphEvaluationContract(recipe.Sha256, TensorGraphEvaluationRoute.FreshSelected,
            sha, sha, sha, sha, sha, "GPU:fixture", 18);
        string directory = Path.GetDirectoryName(fixture.Database)!;
        Guid id = Guid.NewGuid();
        string log = Path.Combine(directory, id.ToString("N") + ".log");
        await File.WriteAllTextAsync(log, "sealed physical run");
        var observation = new TensorGraphObservation(id, new(sha, sha, 1022, .001), 11, 18,
            await BenchmarkEvidenceService.HashFileAsync(log), DateTimeOffset.UtcNow, false);
        var repeat = observation with { ObservationId = Guid.NewGuid(), IntentionalRepeat = true };
        File.Copy(log, Path.Combine(directory, repeat.ObservationId.ToString("N") + ".log"));
        store.RecordEvaluation(contract, repeat);
        Assert.Null(await SelectedTensorGraphBenchmark.FindReusableObservationAsync(store, contract, directory, default));
        store.RecordEvaluation(contract, observation);
        Assert.Null(await SelectedTensorGraphBenchmark.FindReusableObservationAsync(store, contract, Path.Combine(directory, "missing"), default));
        Assert.Equal(observation, await SelectedTensorGraphBenchmark.FindReusableObservationAsync(store, contract, directory, default));
        var timestamp = File.GetLastWriteTimeUtc(log);
        await File.WriteAllTextAsync(log, "edited physical run");
        File.SetLastWriteTimeUtc(log, timestamp);
        Assert.Null(await SelectedTensorGraphBenchmark.FindReusableObservationAsync(store, contract, directory, default));
    }

    [Fact]
    public void Native_qwen_singleton_donors_preserve_exact_source_bytes_and_protection()
    {
        using var fixture = new Fixture();
        const string name = "blk.0.ffn_gate_inp_shexp.weight";
        IndexedTensorSource Singleton(string file, byte marker, string shape, byte[] payload)
        {
            var indexed = fixture.Source(file, payload, headerMarker: marker);
            return indexed with { Tensors = [indexed.Tensors.Single() with { Name = name, Type = "F32", Shape = shape, Length = payload.Length }] };
        }

        var payload = new byte[8192];
        var source = Singleton("source.gguf", 71, "2048,1", payload);
        var normalized = Singleton("native.gguf", 72, "2048", payload);
        var changed = Singleton("changed.gguf", 73, "2048", Enumerable.Repeat((byte)1, payload.Length).ToArray());
        var store = new TensorInventoryStore(fixture.Database);
        foreach (var item in new[] { source, normalized, changed })
            store.RegisterSource(item, "fixture");
        var overrides = new Dictionary<string, string> { [name] = normalized.Sha256 };

        Assert.Throws<InvalidDataException>(() => store.ComposeRecipe(source.Sha256, overrides, new HashSet<string>()));
        Assert.Throws<InvalidDataException>(() => store.ComposeRecipe(source.Sha256, overrides, new HashSet<string> { name },
            allowQwen4NativeSingletons: true));
        var recipe = store.ComposeRecipe(source.Sha256, overrides, new HashSet<string>(), allowQwen4NativeSingletons: true);
        var projected = Assert.Single(recipe.Entries);
        Assert.Equal(source.Sha256, recipe.PrimarySourceSha256);
        Assert.Equal(source.Tensors.Single().Sha256, projected.PayloadSha256);
        Assert.Equal("2048", projected.Shape);
        var matches = store.LocatePayloadBatch([projected, projected with { TensorName = "unknown.weight" }]);
        Assert.Equal(normalized.Sha256, Assert.Single(matches[name]).SourceSha256);
        Assert.Empty(matches["unknown.weight"]);

        overrides[name] = changed.Sha256;
        Assert.Throws<InvalidDataException>(() => store.ComposeRecipe(source.Sha256, overrides, new HashSet<string>(),
            allowQwen4NativeSingletons: true));
    }

    [Fact]
    public async Task QwenCalibratedEncoder_adopts_a_witnessed_payload_without_reencoding()
    {
        if (!OperatingSystem.IsLinux())
            return;

        using var fixture = new Fixture();
        const string name = "blk.0.ssm_beta_alpha.weight";
        const string shape = "2048,64";
        IndexedTensorSource Tensor(string file, string type, byte[] bytes)
        {
            var bare = fixture.Source(file, bytes);
            return bare with { Tensors = [bare.Tensors.Single() with { Name = name, Shape = shape, Type = type, Length = bytes.Length }] };
        }

        var input = Tensor("native.gguf", "BF16", new byte[262144]);
        var donor = Tensor("native-q8.gguf", "Q8_0", new byte[139264]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(input, $"sha256:{input.Sha256}",
            await BenchmarkEvidenceService.ReadLinuxFileStampAsync(input.Path, default));
        store.RegisterSource(donor, "independent-native-witness",
            await BenchmarkEvidenceService.ReadLinuxFileStampAsync(donor.Path, default));
        string root = Path.GetDirectoryName(fixture.Database)!;
        string packDirectory = Path.Combine(root, "packs");
        string encoder = new('a', 64);
        var chosen = await new CalibratedDensePackEncoder(new PythonManager(root), store).ResolveAsync(
            input, "qwen4exp", new Dictionary<string, string> { [name] = "Q8_0" }, new HashSet<string>(),
            donor.Path, input.Path, encoder, 1, packDirectory, root, default,
            expectedPayloads: new Dictionary<string, string> { [name] = donor.Tensors.Single().Sha256 });

        Assert.Equal(donor.Sha256, chosen[name]);
        Assert.False(Directory.Exists(packDirectory));
        string encoderIdentity = BenchmarkEvidenceService.HashJson(new { encoderIdentity = encoder, librarySha = donor.Sha256 });
        string options = BenchmarkEvidenceService.HashJson(new { Method = "native-row-imatrix-v3", threads = 1, RequireQ2KMatrix = false });
        var contract = new TensorEncodingContract(input.Sha256, $"sha256:{input.Sha256}", name,
            input.Tensors.Single().Sha256, "Q8_0", encoderIdentity, options, input.Sha256, []);
        Assert.Equal(donor.Sha256, Assert.Single(store.FindEncoding(contract)).SourceSha256);
    }

    [Fact]
    public async Task Request_readiness_only_counts_unchanged_verified_inventory_files()
    {
        if (!OperatingSystem.IsLinux())
            return;

        using var fixture = new Fixture();
        var input = fixture.Source("readiness-source.gguf", [1, 2]);
        var output = fixture.Source("readiness-output.gguf", [3, 4]);
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(input, "authority", await BenchmarkEvidenceService.ReadLinuxFileStampAsync(input.Path, default));
        store.RegisterSource(output, "pack", await BenchmarkEvidenceService.ReadLinuxFileStampAsync(output.Path, default));
        string hash = new('a', 64);
        var request = new TensorEncodingContract(input.Sha256, "authority", "tensor",
            input.Tensors.Single().Sha256, "BF16", hash, hash, null, []);
        store.RegisterEncoding(request, output.Sha256, "tensor");

        var ready = await store.CaptureVerifiedEncodingReadinessAsync(input.Sha256, input.Path, default);
        Assert.Equal(request.Identify().Sha256, Assert.Single(Assert.IsAssignableFrom<IReadOnlyList<string>>(ready)));

        await File.WriteAllBytesAsync(output.Path, [9, 9, 9, 9, 9, 9]);
        ready = await store.CaptureVerifiedEncodingReadinessAsync(input.Sha256, input.Path, default);
        Assert.Empty(Assert.IsAssignableFrom<IReadOnlyList<string>>(ready));

        File.Delete(input.Path);
        Assert.Null(await store.CaptureVerifiedEncodingReadinessAsync(input.Sha256, input.Path, default));
    }

    [Fact]
    public void Selected_execution_class_admits_a_new_composition_and_rejects_unwitnessed_extents()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("source.gguf", [1, 2], secondPayload: [3, 4]);
        var donorFixture = fixture.Source("donor.gguf", [5, 6], secondPayload: [7, 8]);
        var donor = donorFixture with { Tensors = donorFixture.Tensors.Select(t => t with { Type = "Q8_0" }).ToArray() };
        var alternateFixture = fixture.Source("untested.gguf", [9, 10], secondPayload: [11, 12]);
        var untested = alternateFixture with { Tensors = alternateFixture.Tensors.Select(t => t with { Type = "Q8_0" }).ToArray() };
        var store = new TensorInventoryStore(fixture.Database);
        foreach (var item in new[] { source, donor, untested })
            store.RegisterSource(item, "local");
        TensorRecipe Compose(params (string Name, IndexedTensorSource Source)[] replacements) =>
            store.ComposeRecipe(source.Sha256, replacements.ToDictionary(x => x.Name, x => x.Source.Sha256), new HashSet<string>());

        var first = Compose(("tensor", donor));
        var second = Compose(("second", donor));
        var combined = Compose(("tensor", donor), ("second", donor));
        var unknown = Compose(("tensor", untested), ("second", donor));
        string sha = new('a', 64);
        var route = new TensorGraphEvaluationContract(combined.Sha256, TensorGraphEvaluationRoute.FreshSelected,
            sha, sha, sha, sha, sha, "GPU:fixture", 18, sha);
        SelectedGraphQualification RecordPair(TensorRecipe recipe, string? ordinarySettings = null)
        {
            var selected = route with { RecipeSha256 = recipe.Sha256 };
            var ordinary = selected with
            {
                Route = TensorGraphEvaluationRoute.FreshOrdinary,
                SettingsSha256 = ordinarySettings ?? selected.SettingsSha256
            };
            var construction = new QualifiedGraphConstruction(source.Sha256, recipe.Sha256, donor.Sha256, sha);
            foreach (var contract in new[] { selected, ordinary })
                for (int i = 0; i < 2; i++)
                    store.RecordEvaluation(contract, new TensorGraphObservation(Guid.NewGuid(), new(sha, sha, 1022, .001),
                        11, 18, sha, DateTimeOffset.UtcNow, false,
                        contract.Route == TensorGraphEvaluationRoute.FreshOrdinary ? donor.Sha256 : null));
            return new SelectedGraphQualification(1, selected, ordinary, construction);
        }

        var firstPair = RecordPair(first);
        var qualification = SelectedGraphExecutionClass.Qualify(store, [firstPair, RecordPair(second)]);
        Assert.True(qualification.Admits(combined, route));
        var plan = combined.Entries.ToDictionary(entry => entry.TensorName, entry => entry.Type);
        var expected = qualification.ResolveExpectedPayloads(source, plan, new HashSet<string>());
        Assert.NotNull(expected);
        foreach (var entry in combined.Entries)
            Assert.Equal(entry.PayloadSha256, expected[entry.TensorName]);
        Assert.Null(qualification.ResolveExpectedPayloads(source, plan, new HashSet<string> { "tensor" }));
        Assert.Null(qualification.ResolveExpectedPayloads(untested, plan, new HashSet<string>()));
        plan["tensor"] = "Q6_K";
        Assert.Null(qualification.ResolveExpectedPayloads(source, plan, new HashSet<string>()));
        plan["tensor"] = "Q8_0";
        var ambiguous = SelectedGraphExecutionClass.Qualify(store,
            [firstPair, RecordPair(second), RecordPair(Compose(("tensor", untested)))]);
        Assert.Null(ambiguous.ResolveExpectedPayloads(source, plan, new HashSet<string>()));
        Assert.False(qualification.Admits(unknown, route with { RecipeSha256 = unknown.Sha256 }));
        Assert.False(qualification.Admits(combined, route with { ActualOffloadLayers = 17 }));
        Assert.False(qualification.Admits(combined, route with { ReferenceSha256 = new string('b', 64) }));
        Assert.Throws<InvalidDataException>(() => SelectedGraphExecutionClass.Qualify(store, [firstPair, firstPair]));
        var differentOrdinaryRoute = RecordPair(second, new string('d', 64));
        differentOrdinaryRoute.Verify(store, differentOrdinaryRoute.Selected);
        Assert.Throws<InvalidDataException>(() =>
            SelectedGraphExecutionClass.Qualify(store, [firstPair, differentOrdinaryRoute]));
    }

    [Fact]
    public void Evaluation_identity_separates_routes_coordinates_runtime_and_repeats()
    {
        using var fixture = new Fixture();
        var source = fixture.Source("original.gguf");
        var store = new TensorInventoryStore(fixture.Database);
        store.RegisterSource(source, "local");
        var recipe = store.ComposeRecipe(source.Sha256, new Dictionary<string, string>(), new HashSet<string>());
        string sha = new('a', 64);
        var contract = new TensorGraphEvaluationContract(recipe.Sha256, TensorGraphEvaluationRoute.FreshSelected,
            sha, sha, sha, sha, sha, "GPU:fixture", 18);
        var trace = new GraphPositionTrace(sha, sha, 1022, 0.001);
        var first = new TensorGraphObservation(Guid.NewGuid(), trace, 11.0, 18, sha, DateTimeOffset.UtcNow, false);
        store.RecordEvaluation(contract, first);
        store.RecordEvaluation(contract, first);
        Assert.Equal(first, Assert.Single(store.FindEvaluations(contract, intentionalRepeat: false)));
        Assert.Empty(store.FindEvaluations(contract, intentionalRepeat: true));
        Assert.Empty(store.FindEvaluations(contract with { Route = TensorGraphEvaluationRoute.FreshOrdinary }, false));
        Assert.Empty(store.FindEvaluations(contract with { CorpusSha256 = new string('b', 64) }, false));
        Assert.Empty(store.FindEvaluations(contract with { RuntimeSha256 = new string('c', 64) }, false));
        Assert.Empty(store.FindEvaluations(contract with { RuntimeToolchainSha256 = new string('c', 64) }, false));
        Assert.Throws<InvalidDataException>(() => store.RecordEvaluation(contract, first with { Perplexity = 12 }));
        Assert.Throws<InvalidDataException>(() => store.RecordEvaluation(contract, first with { ActualOffloadLayers = 17 }));
        Assert.Throws<InvalidDataException>(() => store.RecordEvaluation(contract,
            first with { Trace = trace with { CoordinatesSha256 = new string('d', 64) } }));
        store.RecordEvaluation(contract, first with { ObservationId = Guid.NewGuid(), IntentionalRepeat = true });
        Assert.Equal(2, store.FindEvaluations(contract, false).Count);
    }

    private static TensorEncodingContract Request(IndexedTensorSource source) =>
        new(source.Sha256, "local", "tensor", source.Tensors[0].Sha256, "BF16",
            new string('1', 64), new string('2', 64), null, []);

    private sealed class Fixture : IDisposable
    {
        private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory("mq-tensor-db-");
        public string Database => Path.Combine(_directory.FullName, "inventory.db");

        public IndexedTensorSource Source(string filename, byte[]? payload = null, byte headerMarker = 71,
            byte[]? secondPayload = null)
        {
            string path = Path.Combine(_directory.FullName, filename);
            byte[] firstPayload = payload ?? [5, 6];
            byte[] data = [headerMarker, 71, 85, 70, .. firstPayload, .. secondPayload ?? []];
            File.WriteAllBytes(path, data);
            var tensors = new List<IndexedTensor> { new("tensor", "BF16", "1", 4, 2, Hash(firstPayload)) };
            if (secondPayload != null)
                tensors.Add(new("second", "BF16", "1", 6, 2, Hash(secondPayload)));
            return new(path, data.Length, File.GetLastWriteTimeUtc(path), Hash(data[..]), Hash(data[..4]), tensors);
        }

        private static string Hash(byte[] bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));

        public void Dispose()
        {
            SqliteConnection.ClearAllPools();
            _directory.Delete(recursive: true);
        }
    }
}
