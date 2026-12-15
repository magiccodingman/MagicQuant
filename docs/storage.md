# Storage, caching, and reruns

The runtime root and model work directory are different things. With default settings:

```text
<user-home>/MagicQuant/
  MagicQuant_SQLite.db       # measured truth, learned mappings, hardware probe state
  llama.cpp/                # shared native checkout/build
  MagicQuant-Env/            # Python environment

<source-model>/
  *.safetensors             # input weights
  config.json               # source metadata and tokenizer assets alongside it
  MagicQuant/
    GGUF/                   # durable native/base artifacts
    Benchmarks/             # measurements, corpora, reference logits
    Logs/Quantization/      # quantization process logs
    Runs/<run-id>/run.json   # local campaign provenance and terminal status
    ExternalBaselines/      # durable downloaded external GGUFs
    MagicQuant_Combinations_<model>_<imatrix>_<hp>.duckdb
    Final_Outputs/          # pipeline default export directory
    FinalOutput/            # clone default export directory
    PredictionValidation/   # prediction report default
```

Output is configurable and only directories needed by a run are created. Other service-specific files may also appear. Final exports put JSON evidence under `magicquant-manifest/`, including clone configurations, final survivors, replacements, hybrid maps, isolation samples, and bad-trade reports as appropriate to the workflow. `MagicQuantManifestPathService` owns those filenames and links. See [manifests and cloning](manifests-and-cloning.md) for each file's role and the layout to upload.

## Durable truth

SQLite is initialized/migrated automatically when its context is opened. Existing migrations and stored IDs are compatibility boundaries. Back up the database and related model artifacts while the process is stopped before manual moves or experiments. Do not delete the database as routine troubleshooting: it contains measured evidence that can be expensive to reconstruct.

Changing the runtime root selects another SQLite database. It does not move data or the shared native installer. Changing a tensor-group regex/profile changes the applicable evidence scope; normal rebucketing can copy existing learned mappings into the new profile without erasing the original observations. Targeted relearn settings explicitly delete scoped truth after the program's confirmation step.

## Derived candidate space

DuckDB stores the current allowed combinations and prediction materialization. Both writer and reader resolve the same model/imatrix/high-precision filename through `CombinationDatabasePathService`. The pipeline rebuilds candidate data; the database is not interchangeable with SQLite benchmark evidence.

Do not rename its files or add a scope component on only one side of a writer/reader pair. That can make a populated candidate space appear empty.

## Scratch and cleanup

Configured `paths.scratch_roots` hold `.MagicQuant_tmp` directories for owned
leases. Blank configuration uses the model-local fallback. Linux heavy
writers share one claim per resolved physical storage device across
cooperating processes. Graph metadata planning can use a short-lived
lease without a heavy writer claim. Startup cleanup distinguishes live
owners from abandoned leases. See [hardware and storage best
practices](best-practices.md#give-scratch-io-its-own-resources).

External baseline downloads are durable and managed separately from transient quantization artifacts. Startup cleanup runs before commands and model-specific cleanup runs after model paths are initialized. Keep personal files outside both managed scratch and dedicated export directories.

## Tensor inventory and donor packs

With `source.tensor_inventory_directory` configured, the inventory is a
separate SQLite database. It indexes the prepared source in place.
Indexed locations can also refer to retained GGUFs and donor packs.
Preserve the authority and any unique donor bytes alongside the database.
An inventory backup captures identities and evidence, while these files
carry the payloads needed to reconstruct a recipe. Choose a durable directory
outside scratch, export, external baseline caches, and benchmark directories.
The pipeline rejects inventory paths nested within a cache or benchmark
directory that MagicQuant can clear during startup or repair.

Use `magicquant backup-tensor-inventory` for a verified database snapshot.
Use the [retention audit](research/tensor-graphing.md) to find recorded
dependencies or check exact duplicate copies. Before removing a donor
location, verify its alternate, check for active readers and retain any
separately referenced release or rollback artifact. If an exact
qualifying native encoding receipt exists, MagicQuant can regenerate a
missing supported pack and match its payload hash before accepting it.
See [tensor graph commands](commands.md) for the backup and recovery
interfaces.

On POSIX, inspect a disposable generated-pack root with
`python3 scripts/research/audit-tensor-inventory-retention.py INVENTORY --duplicate-root ROOT`.
With writers to those pack roots stopped for maintenance, add
`--coalesce-generated-packs` to consolidate matching generated packs into
one physical copy. Both registered paths remain available. The command
requires exact bytes and compatible filesystem, ownership, mode and
modification time. Unique packs and downloaded donors are retained.
Keep the returned cleanup receipt with the backup and run records.

### Retention and explicit maintenance

Campaign completion, failure and cancellation do not expire inventory
entries. Preserve the database, encoding contracts, verified payloads,
imatrix, compatible benchmark evidence and final models. Scratch leases
and incomplete packs have separate lifetimes. Placing a donor outside the
inventory directory does not make it disposable. The database can still
reference it.

Use the read-only dependency audit before maintenance. On Linux it reports
whether the current file stamp matches a verified catalog entry separately
from the file-length check. A stale or unavailable stamp requires an
independent content check before treating that location as verified. Use the explicit
coalescing option for verified copies of generated packs. A general purge
requires a separate dependency plan covering recipes, encodings, evaluation
receipts, exported manifests, authorities and rollback references. A source
without a recipe edge may still be needed to reproduce a run. The cleanup
path does not currently offer a purge for unique payloads.

### Design for remote archival

A future S3-compatible archive can store immutable payload objects under
their SHA-256 keys with byte length and encoding or container provenance.
Use a versioned manifest to bind the objects to the authoritative source,
tensor names, shapes, encoded types, protected payloads and recipe. Verify
remote object lengths and end-to-end digests before publishing the manifest.
An object-store ETag alone is insufficient. Publish through a conditional
manifest update after every referenced object is verified, and preserve
prior manifest versions for recovery.

Restore only the objects or verified byte ranges required by the recipe.
Validate a fetched payload before marking it ready locally. Track remote
availability and local readiness separately so a benchmark can account for
fetch time, scarce scratch space and reproducible encoding cost. A locally
evictable object must have a verified remote copy and no active reader.
Removing the last durable copy requires explicit maintenance and a fresh
reference check across retained manifest versions. These are design
requirements for a future backend.

## Reproducibility

Retain the exact command, selected YAML, program commit, llama.cpp revision, model source revision/hash, external repository revision pins, imatrix identity/source, hardware plan, and emitted manifests/benchmark reports for a release. Custom repository `revision` can pin a branch, tag, or commit; a commit avoids moving references. Reusing output does not replace recording these inputs.

## Local run provenance

After preflight, each real command creates a unique `Runs/<run-id>/run.json` under the model work directory (or runtime root for setup). It snapshots argv, normalized input configuration, config SHA-256, program/.NET versions, and timestamps. Available llama.cpp revision, Python version/package inventory, final model/profile/imatrix identities, output path, and completion/failure/cancellation status are recorded as execution progresses. An unfinalized `running` record may indicate abrupt termination.

Writes replace the manifest atomically. Records are separate from export cleanup and are **not published automatically**: argv/config may include private paths or URLs. Review before sharing. A missing tool-version field means it could not be obtained, not that the tool had a known default version.

Standalone tensor graph writing checks the actual remaining serialized
bytes against free space on the output filesystem before writing the
payload. It uses the same alignment calculation as its layout report.
If available capacity changes during the write, the temporary output is
cleaned up and a verified standalone is not published.
