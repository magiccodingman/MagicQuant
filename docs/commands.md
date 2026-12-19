# Commands and workflows

See [publication commands and walkthrough](publication.md) to recover older runs, save a TOML and inspect a single recipe. Model writes require explicit confirmation. For reviewed unattended exports use `--approve-writes`.

Run these examples with the NuGet-installed `magicquant` CLI. Replace paths and identities with your own. For source builds, substitute `dotnet run --project src/MagicQuant -c Release --no-build --` for `magicquant`. `mq` in older help is shorthand, not an installed command.

## Config creation and version

`magicquant init-config --output config.yaml` copies the bundled tuning profile without runtime setup and refuses to overwrite a file. `magicquant --version` prints the application version and available source revision.

## Initialize the native runtime

```sh
magicquant initialize-llama-cpp
```

The managed default builds the repository's pinned llama.cpp revision with MagicQuant's durable-imatrix checkpoint patch. Runtime builds live in immutable generations under the shared user installation, in `~/MagicQuant/llama-runtimes`. Setup requires Git and CMake. `--update` builds and selects a new generation alongside existing ones; it does not overwrite a generation that an active process may be using.

Choose another managed build explicitly with `--llama-runtime pinned-vanilla` or `--llama-runtime latest-vanilla`. The first uses the pinned upstream revision without the patch; the second resolves upstream HEAD on its first install or when explicitly updated. Record the resulting runtime receipt/revision when reproducing measurements. The YAML equivalent is `paths.llama_runtime: managed`, `pinned-vanilla`, or `latest-vanilla`; leave it blank for the managed default. `--update` also refreshes dependencies.

Custom paths are a separate mode: provide all three of `--llama-root`, `--llama-bin`, and `--convert-script` (or their YAML path settings). Do not combine custom paths with `--llama-runtime` / `paths.llama_runtime`. Automatic macOS setup is not supported; use a compatible custom llama.cpp installation there. On Linux, automatic setup may request sudo to install system packages.

## Optional durable imatrix checkpoints

`imatrix.execution` can set dataset-build arguments and resource controls, while `imatrix.checkpoint` opts into durable, resumable chunk snapshots. These options apply to dataset-based calibration builds, not a downloaded `imatrix_url`. Checkpointing requires Linux and the managed patched runtime; it is disabled by default. See [imatrix runtime settings](configuration.md#imatrix-build-execution-and-checkpoints) for fields, constraints, and an example. Keep calibration execution settings consistent when reproducing an imatrix.

## Full discovery pipeline

```sh
magicquant pipeline \
  --config config.local.yaml \
  --model-dir /data/models/my-model \
  --architecture-family my-model-family \
  --output-dir /data/exports/my-model \
  --output-name-prefix MyModel
```

The pipeline converts/loads the native source, reviews tensor groups, resolves identity and baselines, measures isolation samples, predicts useful hybrids, validates them, and exports survivors. The exact runtime choices depend on benchmark truth and YAML policy. `evolution` invokes the same implementation. `build-hybrids` also enters the full pipeline; it is not limited to exporting previously selected files.

`--use-imatrix` enables the configured acquisition/build flow. Provide an appropriate `imatrix` source in YAML. `--recheck-hardware-probe` refreshes execution-plan probing after hardware changes. `--skip-tensor-group-confirm` suppresses the tensor-group prompt for an already reviewed unattended campaign; it does not bypass all other confirmations.

## Opt-in pipeline performance tracing

Set `MAGICQUANT_TRACE_PATH` to a new file on the intended diagnostics volume. The trace is newline-delimited JSON with a monotonic clock, nested stages, candidate correlations, routing outcomes, and a terminal status. Use a separate trace file for each invocation. Leave the variable unset for normal operation.

```sh
MAGICQUANT_TRACE_PATH=/data/diagnostics/discovery.jsonl magicquant pipeline --config config.local.yaml --strict-config
python3 scripts/research/summarize-pipeline-trace.py /data/diagnostics/discovery.jsonl \
  --chrome-trace /data/diagnostics/discovery-timeline.json
```

Use `python3 scripts/research/summarize-brrr.py discovery.jsonl --window-seconds 30`
for Brrr v1.2 throughput and rolling preparation reports. New traces mark
discovery readiness and finalization directly. The report separates fresh
requests from evidence reuse and reports scorer-process occupancy as a proxy.
Native useful-inference intervals, eligible slot-time, and a matched evaluator
ceiling require additional measurements. The report gives an N/A reason when
the trace alone cannot establish a metric.
Calibrated dense encoding additionally records verified logical bytes and
contracts at first lookup, then records encoding demand after contract
admission. This boundary can occur after candidate request. It is reported
separately from request-time readiness and from host or device residency.

Pass `--runway-receipt forecasts.jsonl` to include matching, timestamped
single-slot runway forecasts and their observed lease release errors. These
shadow forecasts do not change scheduling. Runway, pending encoding duration,
pending preparation duration, and preparation slack are reported only where
their resource scope and input evidence support the estimate.

The analyzer reports inclusive and exclusive work and elapsed interval unions. Concurrent work can exceed elapsed wall time. Stage unions can also overlap one another. Parent-child span relationships describe instrumentation scope, and coverage differs from a dependency-critical-path calculation. Compare the root span to external process elapsed time to account for startup and shutdown outside the trace.

On Linux, the optional `sample-pipeline-resources.py` script samples a process tree rooted at an owned PID and the selected GPU PCI sysfs directory. Pass its output to the analyzer with `--resources` on the sampling host, or pass the source host's `--clock-ticks` and `--page-size` when analyzing elsewhere. Process samples omit unsampled lifetimes, summed RSS can count shared pages more than once, and GPU counters are device-wide. Encoded and reserved bytes in span outcomes have different meanings from sampled storage I/O. The trace omits raw corpus and logit contents. Review candidate identifiers and route metadata before sharing.

## Clone known tensor configurations

For the complete publisher-to-user walkthrough, including manifest filenames and pointing at another Hugging Face release, see [manifests and cloning](manifests-and-cloning.md).

```sh
magicquant clone-repository-quants \
  --config config.local.yaml \
  --model-dir /data/models/compatible-model \
  --architecture-family my-model-family \
  --source-json /data/releases/source/magicquant-manifest/magicquant.clone-configs.json \
  --output-dir /data/exports/cloned-model
```

Use `--source-repo owner/repo` instead to read a Hugging Face repository. `--source-json` also accepts an HTTP(S) URL. Clone mode rebuilds the tensor configurations and benchmarks them locally; it does not establish that the new model passed full discovery.

Clone mode rebuilds all entries present in the manifest, including configurations originally learned from external providers. It does not use `output.export_external_learned_baselines`, which controls the pipeline's choice between local exports and upstream links. This is useful when cloning to a fine-tuned or uncensored variant that the original provider does not host. Review the [upstream-link versus variant-export guidance](best-practices.md#link-upstream-for-the-same-model-build-locally-for-variants) and [limits of tensor-configuration copying](best-practices.md#limits-of-tensor-configuration-copying).

By default the manifest must match the target tensor inventory. `--allow-missing-manifest-tensors` explicitly allows a strict subset; unmatched target tensors use base quantization. `--missing-manifest-base-quant Q8_0` additionally selects that base quant. Use these only when that compatibility tradeoff is intended.

## Validate predictions against existing measurements

```sh
magicquant validate-predictions \
  --config config.local.yaml \
  --model-dir /data/models/my-model \
  --architecture-family my-model-family \
  --output-dir /data/reports/my-model
```

This writes `prediction_validation_general.csv` and `prediction_validation_general.md`. It uses existing general-category SQLite benchmark truth rather than launching a fresh full discovery campaign. Startup still runs the common dependency validation and stale-artifact cleanup.

For imatrix measurements supply `--imatrix-path /data/imatrix.dat` or `--imatrix-identity-hash <sha256>` to select the exact bucket. Merely enabling `flags.use_imatrix` does not select a validation bucket. Without either option, validation uses no-imatrix truth.

## Rerun and reuse

```sh
magicquant pipeline \
  --config config.local.yaml --reuse-existing-final-artifacts
```

The normal pipeline can reuse scoped measurements, but final export updates approved output names and retains unselected files. Artifact reuse is an additional opt-in: pipeline exports require exact filename and benchmark byte-size matches; clone mode also validates its benchmark JSON rows. A file merely existing is not sufficient.

## Help and exit status

No arguments, `help`, `--help`, or `-h` display top-level help. `<command> --help` and `<command> -h` display command help without config loading, cleanup, database access, or dependency installation.

The host returns `0` on normal completion/help, `2` for an unknown command, `130` for cooperative cancellation, and `1` for an exception caught at the command boundary. Services may handle individual candidate failures and continue a campaign, so also inspect the reported sample failures and final artifacts.

Use `--check-config` on a normal command to validate local inputs without running it.
Use `--strict-config` to reject unknown/inactive YAML settings rather than warning.
See [testing](testing.md) for the opt-in real-model workflow.

## Qualified-candidate rehearsal

Set `qualified_rehearsal` in a pipeline profile to measure one candidate and produce retained benchmark, footprint, and frontier records. Use strict `--check-config` to validate the profile and required paths before runtime setup. Execution needs an existing compatible device plan, reference evidence and confirmed component manifest. When using imatrix it also needs compatible existing calibration. The command releases the scratch model after the measurement. Set `external_recipe_path` and `external_recipe_carrier` to rehearse a previously learned and eligible donor map with the same qualified component. [Configuration](configuration.md#bounded-qualified-candidate-rehearsal).

For an external baseline, keep the original map and receipt, then rehearse the normalized candidate and record its distinct benchmark identity. An earlier original-recipe score belongs to its actual component and reference.


Replay a completed rehearsal from its existing evidence directory even after scratch cleanup.

```bash
magicquant replay-qualified-rehearsal --measurement-dir /data/evidence/measurement --qualification /data/evidence/qualification.json
```

This rewrites `qualified-frontier.json` from compatible retained evidence. The command leaves benchmark receipts intact and requires no model weights, runtime initialization, or GPU access. Use `--max-small-gain-percent` to replay a custom threshold. The default is 4%. The derived context identity changes with the objective, selected measurements, and threshold.

## Index a retained GGUF

```bash
magicquant index-tensor-source --source /models/model-bf16.gguf \
  --revision local-model-revision --inventory /data/tensor-inventory.sqlite \
  --runtime-dir /data/magicquant-runtime
```

Use a runtime directory containing the initialized MagicQuant Python
environment. The command reads the existing GGUF in place and stores
the named revision, exact file digest, tensor metadata and verified
payload extents in a separate SQLite inventory. The revision is a
provenance label. The SHA-256 printed by the command identifies the
actual serialized file. Keep the input available for future indexed
reads. This command does not start discovery, inference, or dependency
installation.

## Back up a tensor inventory

```bash
magicquant backup-tensor-inventory --inventory /data/tensor-inventory.sqlite \
  --backup /backup/tensor-inventory-before-upgrade.sqlite
```

The command saves a consistent snapshot of committed SQLite state and checks
database integrity before making the snapshot available. The destination must
be new. The source schema stays at its existing version. This backs up the
index. Keep the GGUFs and tensor packs referenced by that index for recovery.
When moving a campaign with selected scoring, retain its benchmark receipts
and the inventory's `selected-evaluations/` directory as well. The verifier
checks the sealed native logs before accepting saved scores. A database
snapshot by itself is sufficient to carry the index, but can leave selected
scores unavailable for discovery and frontier reconstruction.

For a selected-graph qualification rehearsal, `pipeline --ensure-qualified-tensor-config KEY`
ensures one previously measured hybrid from the current model, profile, and
calibration cohort has compatible measurement evidence and an independent standalone
control before final selection. Use the ten-field `key` from retained survivor metadata. The option uses the
configured selected qualification, ordinary fallback, candidate budget, and
measurement reuse rules. Final selection still applies its normal criteria.
