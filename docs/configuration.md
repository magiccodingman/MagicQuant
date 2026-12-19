# Configuration and paths

Keep campaign settings in YAML. Use a [publication TOML](publication.md) for independent per-source defaults and per-row actions. This keeps release choices out of measurement identities.

Create the complete editable tuning profile with `magicquant init-config --output config.yaml`, then pass it explicitly with `--config config.yaml`. See [best practices](best-practices.md) for scratch storage and optional Unsloth baselines.

## Loading and precedence

`--config <file>` selects a YAML file; otherwise the executable loads its adjacent `config.default.yaml`. Debug and Release follow the same rule. `config.dev.yaml` is no longer selected automatically.

The loader deserializes the selected file into `MagicQuantYamlConfig`, whose property initializers supply omitted fields, applies supported CLI overrides, normalizes values, and updates `Config.Current` and `MQ.DB.Cache`. It does **not** merge a custom file with `config.default.yaml`. The distributed YAML intentionally differs from C# defaults for some research tuning settings. Copy that whole file to reproduce its profile.

Unknown CLI options, duplicate options, missing values, and values supplied to presence-only flags are rejected. CLI string options generally override nonblank YAML values. Many boolean switches only enable a feature; use YAML to disable it unless a specific negative CLI switch exists. Use `--name value` or `--name=value`; quote paths with spaces using normal shell quoting.

Unknown or inactive YAML keys produce a warning with their setting path and line number; `--strict-config` rejects them. Compare with the commented default file and `src/MagicQuant/Configuration/MagicQuantYamlConfig.cs`. CI strictly parses the distributed examples so their keys cannot silently drift.

## Model-neutral startup

The bundled profile selects no model, architecture, provider repository, imatrix source, GPU limit, or scratch disk. `init-config` produces that same profile. Set model/architecture paths and review output/storage before your first campaign; a blank model is intentionally rejected by preflight.

Standard llama.cpp families and general research thresholds remain populated so the file describes a usable starting policy. These values are not a Qwen preset or a claim that every model shares an optimum. The Qwen/other-family patterns in `src/MQ.DB/tensor_groups.yaml` are model-compatibility rules, not a selected campaign; do not erase them when configuring a different model.

Confirmed-anomaly expansion defaults to built-in Q6_K/Q5_K candidates. Add exact external baseline names only after configuring that source. The [external-provider template](../examples/pipeline-external.yaml) shows this opt-in; it contains placeholders and must be edited before use. Existing explicit local campaign configs are not rewritten.

A split Hugging Face baseline uses the exact first shard as its `file_name` and a full commit SHA as the repository revision. MagicQuant checks that all named shards exist at that revision, downloads them into the model-local external baseline staging directory, and merges the complete artifact before the normal tensor-parity check. Build `llama-gguf-split` in the configured `llama_bin`. Allow temporary storage for a merged copy of the largest donor in the model's external baseline cache. After a successful merge, MagicQuant removes the downloaded shards. The merged GGUF follows the same cleanup lifecycle as an unsplit external baseline. With verified component-excluded discovery, MagicQuant releases the disposable provider GGUF after learning and validating its tensor map, before writing the normalized reconstruction.

## Main sections

| Section | Responsibility |
| --- | --- |
| `paths` | Source model, runtime root, llama.cpp, scratch roots, external cache directory name |
| `identity` | Architecture-family name and explicit alias override |
| `flags` | Imatrix, hardware reprobe, high-precision hybrid policy |
| `learning` | Tensor review, safe profile rebucketing, targeted relearn requests |
| `source` | Optional prepared GGUF construction source and immutable original formats |
| `discovery` | Optional built-in learning anchor and independent ordinary candidate-family ceiling |
| `baselines` | Built-in roles and external repository definitions, including optional revision pins |
| `hardware` | Optional benchmark GPU index and per-GPU usable VRAM limits |
| `imatrix` | Local/remote matrix or dataset source |
| `isolation_pruning` | Isolation gating and damage/tradeoff thresholds |
| `prediction` | Rank-safe KLD fitting and combination memory limits |
| `candidate_selection` | Final candidate windows, fallback attempts, and spacing/tradeoff rules |
| `anomaly_detection`, `synergy_detection` | Bounded contextual probes and evidence adjustments |
| `output` | Export destination, naming, reuse, and external-baseline export policy |
| `readme` | Generated model card title and frontmatter |

## Native llama.cpp runtime

`initialize-llama-cpp` manages immutable runtime generations beneath the selected MagicQuant root. The default is `managed`: a pinned upstream revision built with MagicQuant's durable-imatrix patch. `--update` creates and selects a fresh generation alongside prior builds rather than replacing their files. `pinned-vanilla` selects the same pinned upstream revision without the patch; `latest-vanilla` resolves upstream HEAD when initialized. These modes are selected with `--llama-runtime` or `paths.llama_runtime`. Leave the YAML value blank to use `managed`.

```yaml
paths:
  llama_runtime: managed # managed | pinned-vanilla | latest-vanilla
```

The runtime selection applies to managed installation. A custom installation instead sets all of `paths.llama_root`, `paths.llama_bin`, and `paths.convert_script`; do not set `paths.llama_runtime` with those paths. The matching `initialize-llama-cpp` CLI flags also require all three custom paths. Automatic setup may install system dependencies on Linux and request sudo. Automatic macOS setup is not implemented. Preserve the generated runtime receipt/revision with benchmark provenance because `latest-vanilla` can resolve differently later.

Built-in `standard_baselines_mode` is `all`, `selected`, or `none`. `selected` uses the explicit role lists; an empty list enables none for that role. In `all`, those lists do not restrict built-ins. Custom repositories are configured independently. Native anchors may still be required by the runtime. Historical `standard_only`/`custom_only` comments did not describe implemented filtering modes.

`hardware.benchmark_gpu_index` restricts measured benchmark slots to one backend device ordinal. On Linux ROCm, set `hardware.benchmark_rocm_device_uuid` to the intended `GPU-…` UUID alongside that index for stable physical selection. MagicQuant sets the ROCr mask and removes other ordinal masks for benchmark children to avoid applying visibility filters twice. Launch calibration and other native tools with the intended ROCr UUID as well. Omit the setting to let MagicQuant discover shared and independent GPU slots.

`hardware.benchmark_lazy_mode` optionally passes `--lazy-mode` to llama.cpp benchmark and GPU probe commands. Use quoted `"on"`, `"off"`, or `"auto"` with a runtime that supports the option. Omission leaves the runtime default in place and keeps existing evidence identities. Explicit values scope execution-plan caching and benchmark evidence. The setting requests a placement policy. Confirm actual buffer placement in runtime logs. Calibration placement is configured separately.

Local imatrix datasets are identified by their contents as well as their path and split. Editing a JSON or JSONL dataset in place rebuilds its imatrix. A cached local imatrix created before dataset hashes were recorded also rebuilds once.

## Imatrix build execution and checkpoints

`imatrix.execution` and `imatrix.checkpoint` are optional, separate controls for dataset-based matrix generation. They do not change benchmark execution settings. They are not accepted when `imatrix_url` is the active source. With both sections omitted, the existing dataset-build arguments and runtime behavior are used.

`imatrix.execution.profile: memory_constrained` selects a conservative preset: DIO loading, no host buffer, and no pinned CUDA host memory unless explicitly overridden. Optional fields can tune native imatrix execution:

| Field | Effect |
| --- | --- |
| `context_size`, `threads` | Set the chunk context size and CPU thread count. Omission keeps llama.cpp defaults. |
| `batch_size`, `micro_batch_size`, `gpu_layers` | Set batch, microbatch, and GPU-layer arguments. |
| `devices` | Ordered list of llama.cpp device names, such as `[ROCm0]`, or `[none]` for CPU execution. Device names are resolved inside the launch environment's physical visibility mask. |
| `split_mode`, `tensor_split`, `cpu_moe` | Select multi-GPU split behavior or CPU MoE handling. |
| `load_mode`, `lazy_mode`, `no_host`, `no_pinned_host_memory` | Control model loading and host-memory behavior. |
| `fit`, `fit_target_mib`, `moe_cache_mib` | Set `fit` to `"on"` or `"off"` and configure the corresponding llama.cpp memory/cache options. |
| `paced_read_library`, `paced_read_mib` | Optionally pace DIO reads through an interposer. Both are required together; this is Linux-only, requires `load_mode: dio`, and the library path must exist. |
| `max_runtime_hours` | Set the build watchdog limit; defaults to 168 hours. |

Durable snapshots are an explicit opt-in. They require Linux and a matching **managed** runtime receipt. `interval_chunks` must be positive. `resume` defaults to `true` and requires an explicit `imatrix.execution.gpu_layers` value, including `0` for CPU. Resumable builds default to `fit: "off"` and reject `fit: "on"` because live VRAM can change placement between launches. The checkpoint identity binds the source model, ordered corpus, runtime binary and libraries, arguments, hardware, selected environment, pacing library and interval. A changed identity is rejected instead of mixing incompatible partial calibration. Move an incompatible checkpoint directory before starting a different calibration. MagicQuant keeps the two latest durable snapshots during the build and removes them after the normal imatrix and its success receipt have been published.

```yaml
imatrix:
  execution:
    profile: memory_constrained
    batch_size: 128
    micro_batch_size: 64
    gpu_layers: 8
    max_runtime_hours: 72
  checkpoint:
    interval_chunks: 32
    resume: true
```

The example values are illustrative, not a recommended hardware profile. Configure execution for the intended model and machine. Checkpointing affects dataset-based calibration identity, so retain these settings and the managed runtime receipt when reproducing or reusing calibration.

## Path contracts

Paths do not expand shell variables or `~` inside YAML. Prefer absolute paths. Relative `--config`, model, runtime, llama.cpp, dataset, and scratch paths resolve against the process working directory, **not** the YAML file's directory.

| Setting / command | Blank default | Relative value |
| --- | --- | --- |
| `paths.magic_quant_root` | `<user-home>/MagicQuant` | Process working directory |
| `paths.model_dir` | Required for model commands | Process working directory |
| Model work directory | `<model>/MagicQuant` | Derived from model path |
| `pipeline` / `build-hybrids` output | `<model>/MagicQuant/Final_Outputs` | Under `<model>/MagicQuant` |
| Clone output | `<model>/MagicQuant/FinalOutput` | Process working directory |
| Prediction validation output via CLI | `<model>/MagicQuant/PredictionValidation` if no YAML output | Process working directory, exact destination |
| Prediction validation with YAML output only | `<output.output_dir>/PredictionValidation` | YAML output resolves against process working directory |

These historical output differences are preserved for existing campaigns. `OutputPathService` owns the rules. An absolute `output_dir` avoids ambiguity.

`external_baseline_cache_dir_name` is intended to be a folder name beneath the model work directory; use a simple name such as `ExternalBaselines`. Scratch roots are separate from durable downloads. They need not be physically distinct disks, but the scheduler's one-heavy-writer-per-root policy assumes you choose them thoughtfully.

## Model metadata and compatibility

`readme.frontmatter` accepts arbitrary scalar/list metadata. Set `license`, `base_model`, and other provenance fields for the actual exported model; no model license is inferred for you.

`candidate_selection.adaptive_restoration_enabled` defaults to `false`. When enabled, MagicQuant can try learned donor swaps around one measured low-bit frontier point. The controls `adaptive_restoration_max_singles` and `adaptive_restoration_max_pairs` default to 3 and 2. A stock starting point can require one additional full rebuild comparison. The optional `candidate_selection.conditional_discovery_max_new_requests` caps new requests shared by interior near-miss confirmation, late isolation rescue and restoration. Existing compatible results are available at a zero cap. Valid full measurements are included in the measured frontier archive. See [Phase 4 research](research/phase4.md) for the proposal and stopping policy.

The old `evolution`, `survival`, sensitivity-group, brain-layer, and collapse-penalty config surfaces had no active consumers and have been removed from the typed configuration. Old YAML containing them is tolerated with warnings unless `--strict-config` is selected; they do not tune the current algorithm. See `candidate_selection` and the research wiki for current selection policy.

## Preflight and cancellation

Normal runs validate local inputs before applying global state, creating runtime directories, installing dependencies, or cleaning artifacts. `--check-config` performs only this check. Non-finite numeric values and null required sections are rejected. Clone preflight requires one source manifest/repository, and model discovery requires explicit architecture-family identity.

Exports cannot contain the source model/runtime root or overlap protected model work directories such as GGUF, Benchmarks, Logs, Runs, and ExternalBaselines. Physical symlink targets are considered. These guards do not make arbitrary existing export contents safe: still choose a dedicated directory.

Ctrl+C requests cooperative cancellation, stops active native work, and returns status 130. A second Ctrl+C requests immediate OS termination. Process/lease cleanup is cooperative; forced termination or power loss can still require stale-artifact cleanup on the next run.

On Linux, `hardware.scratch_capacity_multiplier` sets the temporary candidate byte budget per physical scratch device. It defaults to `1.0` times the authoritative GGUF length and accepts decimal values of at least `1.0`. Scratch roots on the same physical disk share that budget. Each filesystem must also have enough available blocks. The reservation survives through scoring and cleanup. Durable tensor inventories and packs have an independent lifecycle. Other applications can still use free space on those devices.

`hardware.experimental_scratch_overlap` remains available for older or specialized paths that use the original single-root reservation model.

`hardware.selected_donor_prefetch_mib` requests up to the given number of MiB of donor ranges before an eligible fresh selected score enters the GPU queue. It defaults to `0`. Linux applies this as a page-cache hint. Keep the same donor and numerical contracts when comparing prefetch settings.
On Linux, `hardware.selected_gpu_concurrency_receipt_path` points to an optional JSON receipt for qualified independent selected evaluators on a single ROCm device. With no receipt, they remain exclusive. The receipt applies only after both ordinary controls pass and live evaluation matches the selected graph class. Conventional evaluation, hardware probes, and different classes retain exclusive device access.

Use values established on the intended hardware for the receipt's `Version` (currently `1`), `ClassSha256`, `RocmDeviceUuid`, `PciAddress`, `Ngl`, `MaximumSlots`, `MaximumSerializedBytes`, `ReservationBytes` (per evaluator), and `SafetyMarginBytes`. The scheduler checks live dedicated VRAM and reserves headroom for every admitted child, including children still starting. This can underfill a device on purpose because the live VRAM reading can already include some of those reservations. Missing device telemetry or a mismatched receipt leaves the ordinary exclusive route available. A receipt is scoped to a single process and does not coordinate other applications. Each evaluator has its own model and context allocations.

A same-device receipt can also include measured per-evaluator `HostReservationBytes`.
When present, admission rechecks Linux `MemAvailable` after reserving system
headroom from `MemTotal`. Configure `hardware.selected_host_pressure_target_percent`
to set the target (90 by default for a host-qualified receipt). Setting a target
requires a host-qualified receipt for concurrent admission. Missing host
telemetry or incompatible receipts keep ordinary evaluations exclusive.
This check applies to new shared admissions and does not set a cgroup quota,
terminate running evaluations, or reclaim system cache.

Within one Linux process, scratch roots on the same detected block
disk share a writer slot. Separate partitions on the same disk share
that slot as well. Distinct detected disks can write in parallel.
Coordination across separate MagicQuant processes and exact accounting
for multi-device storage stacks still require separate operational
allocation.

When repeated GGUF tokenizer metadata parsing dominates preparation, opt in
with `source.fast_tokenizer_directory: true`. It preserves the existing metadata
fingerprint and leaves tensor payload verification intact. It accelerates four
tokenizer arrays by retaining their raw field boundaries, and checks file
identity across the read. The default uses the standard GGUF reader.

## Discovery anchor and prepared GGUF source

Leave both sections unset to keep the ordinary Q8_0 search and native-source evaluation. The anchor and source settings can be used independently. For a plain-language introduction to these controls, see [Understanding MagicQuant](understanding-magicquant.md#protect-the-parts-you-do-not-want-changed).

```yaml
discovery:
  anchor_bit_range: 4
source:
  gguf_path: /path/to/prepared-model.gguf
  freeze_formats: [NVFP4, MXFP4]
```

Start a family-four search with `magicquant pipeline --config model.yaml --anchor-bit-range 4`. Use `--anchor-baseline Q4_0` to select a specific carrier. A family request uses the existing preferred ordering, so family four normally selects Q4_K_M. A missing family or required imatrix produces an error. A recipe within the selected family can retain intentionally higher-precision assignments.

Optionally set `discovery.candidate_max_bit_range` or `--candidate-max-bit-range` to control the highest nominal family for other candidates independently of the carrier. The carrier remains available for its measurements and inherited states. An unset ceiling keeps the existing family behavior. The ceiling further filters enabled recipes and does not enable imatrix or override architecture compatibility.

```yaml
discovery:
  anchor_baseline: Q4_K_M
  candidate_max_bit_range: 6
```

For example, `magicquant pipeline --config model.yaml --anchor-baseline Q4_K_M --candidate-max-bit-range 6` learns in a Q4_K_M context while allowing configured candidate recipes through family six. The separate ceiling also scopes derived candidate databases.

Use `--source-gguf /path/to/prepared-model.gguf --freeze-formats NVFP4,MXFP4` to search around protected tensor formats. The model directory still supplies the normal metadata and architecture configuration. The prepared GGUF is the construction input and evaluation reference. It must already be loadable by the chosen toolchain. Packed checkpoint conversion and runtime support depend on the format and converter.

A frozen tensor retains its encoded type, shape and bytes, including recognized companion scales and per-tensor GGUF options. Generated assignments inherit these values. Explicit clones that request a conflicting type fail. Protection membership is resolved from the original source; assigning a protected format to an eligible tensor later does not freeze it. Partially protected groups remain discoverable through their eligible members. Fully protected groups leave the search space. A run with every multidimensional tensor protected stops before benchmarks or candidate construction.

The discovery anchor supplies the carrier for isolation learning. The source artifact supplies the production reference logits. First-class mixed native anchors and independent primary reference artifacts are research follow-ups. A request such as `--anchor-baseline native` fails validation. See the [research record](research/anchors-preservation-phase3.md) for qualification boundaries and the earlier [preservation record](research/anchors-preservation.md) for examples.

### Optional authoritative tensor inventory

Set `source.tensor_inventory_directory` to a durable directory outside
disposable scratch to index the prepared or converted GGUF in place. The
inventory records exact tensor extents and source provenance. See
[Tensor Graphing](#tensor-graphing) below for restart behavior, current
graph construction, selected evaluation admission, and native fallback.
For the concept and worked examples, see the [tensor graphing wiki](../wiki/docs/Tensor-Graphing.md).

### Experimental interior confirmation

Set `candidate_selection.interior_near_miss_tolerance` to a small positive KLD margin if you want one extra confirmation when the ordinary interior queue is empty. The default is `0.0`. The candidate still has to fit the actual byte window and beat the measured line. New measurements consume the shared conditional budget. Compatible cached measurements can be used at a zero cap. Stock anchors and near-anchor safeguards retain their existing policies.

```yaml
candidate_selection:
  interior_near_miss_tolerance: 0.0015
```

### Isolated reference scoring

The research command below uses a prepared GGUF solely for reference logits. Provide the pinned llama.cpp tools, the matching Python GGUF package, a corpus, and one or more candidate GGUFs. The command creates a new evidence directory. Architecture, ordered tokenizer metadata and output vocabulary must match. Chat templates are outside the token-level comparison. The official Gemma Q4_0 file used in the research fails the strict contract. This command does not change the production pipeline's objective.

```sh
python scripts/score_reference.py /path/to/llama/bin reference.gguf corpus.txt new-evidence candidate.gguf
```

### Reconstructing a qualified component from a clone manifest

For clone manifests with an artifact-level `componentQualification` receipt, pass `--qualified-component-gguf` to `clone-repository-quants`. Supply a local GGUF carrying all declared component tensors and keep it outside the clone output directory. The command checks the authoritative checkpoint, complete tensor map, exact component bytes, companion tensor options, and source-immutable ownership. A normal exact-map clone can use a compatible architecture. This qualified transfer requires the original authoritative checkpoint. Use a MagicQuant version that supports component qualification to reconstruct these files.

### Bounded qualified-candidate rehearsal

On the ordinary pipeline, `isolation_pruning.exclude_exact_source_component_from_size_ratios: true` applies component-excluded bytes to isolation savings thresholds and bad-trade ratios. It requires `source.freeze_tensor_names` and a matching preservation footprint for each current measurement in that isolation run. If a compatible measurement lacks its footprint receipt, MagicQuant rebuilds and verifies the artifact before using it. A measurement can still be reused when the rebuilt artifact has the same verified numerical identity. Diagnostics and rescue still carry physical file sizes, and the prediction store, final ranking, and hardware planning continue to use their existing coordinates. The default uses total serialized bytes for isolation.

Set `candidate_selection.exclude_exact_source_component_from_near_baseline_growth: true` independently to apply the component-excluded denominator in live near-baseline search. Both measured and predicted size windows remain indexed in serialized bytes. The predictor verifies the common fixed byte count across its size inputs, and the selector verifies the current measured anchors before applying the translated limits. Ranking, storage ceilings and hardware planning still use their existing coordinates.

Set `hardware.benchmark_max_offload_layers` to a positive layer ceiling when constraining a shared workstation. Capacity discovery starts at that ceiling or the architecture limit, whichever is lower. Ordinary candidate planning can select fewer layers and cannot exceed the ceiling. A qualified rehearsal whose reference route exceeds the ceiling fails admission. Changing the ceiling changes the hardware and numerical execution identities, so an earlier plan is not silently reused.

An optional `qualified_rehearsal` section makes `pipeline` stop after one measured candidate under the configured discovery anchor. It uses the prepared source in `source.gguf_path` and requires an explicit `hardware.benchmark_gpu_index`. Bind the intended physical GPU in the launch environment. The rehearsal requires an existing matching GPU plan, frozen General corpus and reference logits with an evidence sidecar that records the successful GPU and offload layer count, and a previously confirmed component manifest. If imatrix is enabled, it can reuse compatible existing calibration. The rehearsal exits on a cache miss instead of starting hardware probes or rebuilding calibration. It uses the recorded reference offload, bypassing the file-size estimate and lower-layer fallback for the comparison.

~~~yaml
qualified_rehearsal:
  qualification_path: /data/evidence/qualification.json
  component_gguf_path: /data/models/qualified-component-carrier.gguf
  corpus_path: /data/evidence/general.txt
  reference_logits_directory: /data/evidence/native-reference
  maximum_artifact_bytes: 64000000000
  token_target: 2048
~~~

Size and token limits in this example are illustrative. Set them for the authorized workload. The artifact byte budget is checked at admission, monitored during quantization, and verified before benchmarking. The writer is canceled and reaped if a sample exceeds the budget. This monitor allows transient overshoot between samples, so the scratch filesystem still needs headroom. Keep the candidate on a managed scratch root. A successful rehearsal retains the numerical evidence and a resource footprint under the configured output directory and cleans the leased GGUF.

Set `maximum_optimization_bytes` to apply an optional ceiling to serialized bytes excluding the verified fixed component. MagicQuant translates it into a physical staged-write ceiling by adding the component payload and taking the smaller of that result and `maximum_artifact_bytes`. Both limits are recorded with the measurement. The component-excluded size includes remaining GGUF overhead and does not estimate VRAM.

To rehearse one normalized external recipe, set `external_recipe_path` and `external_recipe_carrier` under `qualified_rehearsal`. Supply a JSON object with `originalArtifactIdentity` (the original donor GGUF SHA-256 or the split artifact identity below), `originalTensorAssignments` (the complete tensor-name-to-encoding map), and `eligibility` set to `ComponentAndDiscovery`. Select the built-in carrier matching the donor recipe’s nominal family where supported. This sets the quantizer carrier and calibration policy. The original donor GGUF can stay offline. The rehearsal rebuilds the map from the authoritative source, inserts the qualified payload, and retains the original and normalized recipe records alongside the measurement. Without these fields the rehearsal measures the built-in anchor.

Use one confirmed component manifest across the normalized baseline profiles in a comparison. Pin the imatrix separately. An acquired donor recipe supplies assignments and does not establish which imatrix is compatible with the qualified component.

For a split donor, also supply `originalShards` with each shard's repository-relative `path`, `bytes`, and `sha256`. The split artifact identity is the SHA-256 of compact JSON containing `Schema` set to 1 and `Shards` sorted by path using ordinal comparison. Each entry has `Path`, `Bytes`, and lowercase `Sha256` fields in that order. This identifies the declared shard set. It does not establish that the bytes were downloaded and verified.

To measure a contextual restoration on the built-in anchor, set `restore_group` to one semantic group such as `attn_q`. This produces one candidate with the group's mutable tensors restored to the source precision. Source-immutable tensors and the qualified component retain their payloads. The setting cannot be combined with an external recipe. Run the unmodified anchor separately under the same evaluation conditions to obtain a matched comparison. The archive reports the difference between two KLD scores against the shared reference.

Set `qualified_rehearsal.use_authoritative_source_component: true` to rehearse one built-in candidate with the exact-name tensors preserved from `source.gguf_path`. Provide `source.freeze_tensor_names` and omit the qualification and donor fields. This mode requires compatible cached hardware, reference and calibration inputs, uses the same byte and token ceilings, and records source preservation rather than a compressed component qualification. It currently supports a fresh measurement only.

For a watchdog-supervised rehearsal without a cached capacity plan, optionally set `use_fixed_single_gpu_route: true` and supply both a GPU index and an offload ceiling. The configured layer count is the single requested route. Set `prepare_reference_only: true` on the authoritative-source profile to generate one native General reference into a new directory and exit before candidate construction. Use the same route, evaluator, corpus and token budget in the subsequent candidate profile. Fixed rehearsal uses complete contexts. Set `fixed_context_length` to choose their length, which defaults to 2048. MagicQuant uses one sequence, caps batch at 128 and microbatch at 64, limits the process to the configured number of chunks, confirms the loader offload count, and disables flash attention and process retries. The fixed route supplies no general capacity estimate. Set `maximum_hash_read_mib_per_second` to pace SHA-256 reads of rehearsal files and protected tensor payloads of at least 1 GiB. This preserves artifact verification and can lengthen startup. On Linux, `retain_authoritative_digest: true` retains a completed native-source hash in the rehearsal output directory. Reuse checks the source path, filesystem device and inode, size, modification time and kernel change time. Keep the receipt directory local and trusted. A missing or mismatched receipt requires a fresh full read. To use direct I/O for that read on a compatible Linux filesystem, set `use_direct_authoritative_hash_reads: true` with a positive hash read limit and retained digest mode. MagicQuant verifies the byte count and reports a direct-read failure instead of silently falling back to a buffered scan. With `prepare_reference_only` and `retain_authoritative_digest` enabled, set `prepare_authoritative_digest_only: true` to complete that file read and exit before configuring or running GPU evaluation.

For a single built-in candidate with several groups restored to native precision, use `restore_groups: [attn_q, attn_kv]`. Supply either this list or the existing `restore_group` option. The run still measures one candidate under the same byte and token ceilings. Replay carries the full group set and matches transfer estimates only against that same set and precision. When the same carrier has compatible measurements for each single restoration, replay also compares the joint result with the sum of the individual changes in reference KLD and component-excluded bytes. A missing witness leaves the interaction unreported. The interaction is a residual in shared-reference KLD and does not measure direct divergence between the candidates.

Set `reuse_compatible_measurement: true` to let a restarted rehearsal reuse a completed sample from the same output directory before acquiring scratch space. Reuse requires a validated single-GPU route, matching offload and numerical evidence, the same normalized recipe or built-in candidate, matching applied calibration, and a verified artifact footprint that fits the current ceilings. The default takes a fresh measurement. Set `require_retained_measurement: true` to verify restart compatibility without allowing a new physical candidate on a cache miss. This mode still validates the current runtime, reference, and calibration inputs before it can reuse evidence.

The completed run also writes `qualified-frontier.json`. It combines retained measurements on the same resource objective and comparable evaluator, corpus, reference and runtime route. It reports Pareto frontiers for serialized bytes and component-excluded bytes, with fixed tensor encodings, remaining tensor payload, and GGUF overhead where recorded. The file-size fields describe encoded storage. The evaluation route and any model buffers observed in the verified llama.cpp loader log are reported separately. Loader buffer sizes are allocations for model weights and do not establish peak VRAM, host RSS, or physical page residency. With an identical verified component in every row, the two frontiers contain the same candidates. Percentage-based pruning and growth limits can still differ. The report can be reconstructed from the saved evidence after the corresponding scratch models have been deleted.

The retained frontier also reports the size-only bad-trade gate against the current measurement. It shows the percentage under total serialized bytes and under the component-excluded objective. These comparisons are diagnostic and apply no pruning.

When two compatible stock carriers each have an unmodified measurement and a measurement with the same group restored, replay also reports cross-carrier transfer error. It applies one carrier's measured size and reference-KLD changes to the other carrier and checks the result against that carrier's measured restoration.

Completed rehearsals also retain `qualified-loader-placement.json` with named component lazy-read observations and loader-reported model buffer sizes. The associated evaluator log is required to replay a measurement that has this receipt.

Use `source.freeze_tensor_names` to preserve specific tensors directly from the authoritative source. Names are exact and case-sensitive. For example, `freeze_tensor_names: [per_layer_token_embd.weight]` protects the Qwen4 table and recognized scale companions while leaving other BF16 tensors eligible for quantization. An unknown name fails when MagicQuant reads the authoritative GGUF. This mode retains the original encoded bytes. Using a separately qualified payload for the same tensor would conflict with source-immutable ownership. Source-name preservation has its own run and evidence identity. Ordinary discovery still uses the total serialized size objective.

A bounded candidate rehearsal can set `qualified_rehearsal.expected_applied_imatrix_sha256` to pin the bytes of the active calibration matrix. Use a separate expected SHA-256 for each arm of a matched calibration comparison. It requires imatrix to be enabled. A missing or different applied matrix stops the rehearsal before candidate construction or measurement reuse. Corpus and qualification evidence are validated separately.

`discovery.exclude_exact_source_component: true` enables both live component-excluded isolation ratios and candidate-growth calculations and requires verified footprint evidence. For the Qwen4 BF16 Engram policy, include `per_layer_token_embd.weight` in `source.freeze_tensor_names` and set `discovery.exact_source_component_tensor_names: [per_layer_token_embd.weight]`. This permits protecting a PLE helper without excluding its bytes or requiring it to be lazy-loaded. If the component list is omitted, all exact frozen names retain the previous accounting and placement behavior. Leave the setting off for conventional discovery. The legacy per-mechanism switches remain available.

Use `source.expected_frozen_tensor_types` to pin the encoded type of a named protected tensor in a prepared `source.gguf_path`. A BF16 Engram production profile sets `per_layer_token_embd.weight: BF16` in that map and also lists the tensor under `source.freeze_tensor_names`. Input metadata must match before the tensor can participate in the configured preservation policy.

Set `discovery.serial_candidate_preparation: true` to prepare and evaluate one planned baseline or candidate group at a time. This preserves plan order during targeted recovery. Provider directory prefetch remains independent. The default is `false`.

For a bounded ordinary-pipeline rehearsal, `discovery.maximum_physical_quantizations` caps native quantizer launch attempts per invocation. Use zero to allow only routes that avoid launching the native quantizer. Failed launches consume a slot. Reused evidence and existing artifacts that bypass native construction do not. The limit does not cap conversion, calibration or benchmark time. Use the workstation watchdog and an overall deadline for those stages.

Set `imatrix.required_existing_sha256` to a qualified matrix digest when the ordinary discovery run must use existing calibration. The matrix must pass the existing corpus and source compatibility checks. The pipeline refuses missing or mismatched calibration before targeted relearning and cannot silently regenerate it. Enable `flags.use_imatrix` and leave force rebuild disabled.

To use an independently verified matrix kept outside the canonical acquisition directory, set `imatrix.required_existing_path` to its absolute path along with `imatrix.required_existing_sha256`. MagicQuant reads the pinned file directly, verifies its digest and applies any required chunk-count and chunk-size checks. Keep the original calibration provenance with the artifact. The explicit path verifies artifact identity and coverage, while canonical acquisition sidecars describe the local acquisition history.

`clone-repository-quants` also accepts this explicit path and digest with `flags.use_imatrix` enabled. It verifies the matrix before constructing any clone and refuses rebuild mode. Use the original calibration provenance to establish compatibility with the target weights.

For segmented GGUF calibration, also set `imatrix.required_existing_chunk_count` and `imatrix.required_existing_chunk_size` to the full expected coverage. The pipeline checks both values in the GGUF header before targeted relearning. These fields require the pinned digest and reject legacy matrices that lack the required metadata.

Enable `hardware.require_lazy_component_placement` with `benchmark_lazy_mode: on` on a runtime that reports lazy reads for exact frozen tensor names. The perplexity evaluator records verbose loader output and rejects a result if the named component is absent from the lazy-read report. The stricter requirement changes the numerical route's evidence identity. The report confirms the loader's policy for the tensor. Physical host residency, storage traffic and accelerator allocation require separate measurements.

When component exclusion and required lazy placement are both enabled, provide an explicit benchmark GPU and offload cap. The ordinary benchmark scheduler caps its initial route at the smaller of the measured native and carrier offload depths, subject to that configured cap. It does not extrapolate from serialized artifact bytes in this mode. The evaluator can still use the existing lower-offload recovery path.

### Selective external baseline type maps

Set `baselines.prefer_pinned_directory: true` to try learning a
Hugging Face GGUF type map from a pinned commit on Linux.
The learned types pass through the existing donor parity and
normalization checks. MagicQuant rebuilds from the authoritative
local model and records the pinned provider object and directory
digest beside the quantizer log. It does not import provider
payloads through this setting. The normal full-download route
remains available when the directory cannot be acquired, the
revision is unpinned, or the shard declarations are inconsistent.
For split donors, each shard has its own pinned receipt and offsets.
Only the combined tensor type and shape map participates in learning.

## Tensor Graphing

> **Release-specific reference:** The settings below describe the existing implementation, including historical research admission requirements. General-purpose graph-first construction is being integrated to replace those requirements. Do not use this section as an architectural prescription or invent qualification receipts for new models. See the [design and evidence](../wiki/docs/Tensor-Graphing.md).

For the motivation, worked examples, and measured results, start with the
[tensor graphing wiki](../wiki/docs/Tensor-Graphing.md).

Set `source.tensor_inventory_directory` to a persistent directory on the
intended storage volume. MagicQuant indexes the native GGUF in place. On
Linux it can reopen an unchanged indexed file after checking its file stamp
and directory digest. The first scan reads all tensor payloads. The SQLite
inventory and its registered tensor packs are reusable state.

`baselines.prefer_pinned_directory: true` attempts a header-range read for
commit-pinned external providers. It learns the provider's original tensor
assignments and then reconstructs the normalized local artifact according to
the active calibration and preservation policy. An unsupported provider
range response uses the conventional download path. An exact remote tensor
pack carries separate object, interval and payload proof and requires a
trusted payload digest.

`source.prefer_verified_tensor_graph: true` permits qualified graph
reconstruction for eligible recipes. Set `source.selected_graph_qualification_path`
to a JSON file containing a paired ordinary/selected receipt or an array of
such receipts. One recipe may have several qualified evaluation routes with
the same construction proof. Each route and native invocation must resolve
unambiguously. The candidate recipe, reference, corpus, coordinates, runtime
libraries, settings and physical route must match. A built-in baseline can learn its tensor
map from a selected run when an exact native-construction receipt matches
and selected scoring succeeds. Forced relearning uses the ordinary
artifact path. A receipt without independently proven standalone
construction is insufficient for learning.
On Linux, `source.calibrated_dense_graph: true` lets supported LFM3
discovery candidates compose recipes from the in-place BF16 source and
the active imatrix. The native policy supplies the tensor type plan. The
encoder validates the supported operator, geometry and format classes,
and encodes only missing variants. For ordinary scoring, MagicQuant can
assemble the recipe as a standalone GGUF and verify every tensor payload
before use. The same graph recipe can supply a final standalone export.
Fresh selected evaluation requires either an exact paired recipe receipt
or a qualified composition class, with independently attested payloads.
Unsupported construction plans use the native quantizer. Calibrated dense
graphing is opt-in.

The experimental `source.selected_graph_class_qualification_path` accepts
an LFM3 schema 1 composition manifest of independent paired witnesses.
The Qwen4 schema 2 route also requires an unambiguous witnessed payload
for every planned encoding before it can construct a graph, with the
authoritative Engram and protected PLE tensors frozen. A byte-parity
receipt alone cannot qualify either runtime route. A candidate can use
selected scoring when the witnesses cover its exact
per-tensor payloads and share the same primary, calibrated encoder, imatrix,
corpus, reference, runtime and physical route. The manifest records each
witness's native invocation. A candidate still needs its own validated native
output metadata and its own evaluation observation. If the loader contract
or manifest cannot be verified, MagicQuant can score the assembled standalone
recipe. This option requires a managed quantizer with the native dry-run
metadata capability and an explicit ROCm device UUID for selected scoring.
The first freshly scored witness and the first freshly scored composition
outside the witness set each get a paired ordinary check in a campaign.
MagicQuant retains both measurements and suspends further fresh selected
scoring for that class if the check fails. It can continue using ordinary
scoring of the prepared graph recipes. Cached measures keep their exact
evidence requirements.

Set `discovery.force_fresh_candidate_scores: true` in an isolated
qualification run to bypass compatible candidate score reuse while
retaining calibration, reference evidence and tensor packs. Use a clean
campaign database when comparing the effect of a warm tensor inventory.
The setting bypasses persisted score reuse at execution. It does not
clear prior discovery state or change within-run request deduplication.

Calibrated graph discovery independently reconstructs and scores finalists
before release selection. Set `discovery.verify_standalone_finalists: true`
in the conventional comparison arm to include the same independent finalist
work in elapsed-time and frontier comparisons.

When the construction proof matches but selected evaluation is unavailable,
MagicQuant can reconstruct the exact qualified standalone and score it with
the ordinary loader. The complete serialized hash must match before the
scratch GGUF becomes available to the benchmark. A missing construction
proof or a reconstruction mismatch uses native quantization.

Virtual projected bytes describe standalone GGUF serialization. They do not
measure VRAM or physical model residency. Standalone qualification checks
both effective payloads and metadata, performs a fresh ordinary evaluation
and records final reconciliation separately from earlier discovery evidence.

### Pipeline performance trace

The current release exposes opt-in trace collection. Automatic, checkpoint-aware Brrr reporting is the intended replacement; see [performance accounting](../wiki/docs/Brrr-Performance.md) for the design and metric interpretation.

Set `MAGICQUANT_TRACE_PATH` to a new JSONL file on the intended storage
volume before running `pipeline`. Tracing is optional and does not change
candidate selection or measurement identity. It records correlated
monotonic spans and explicit route outcomes. Keep this trace with the run
manifest and stage receipts. Native command arguments and raw corpus or
logit contents are excluded.

Use `python3 scripts/research/summarize-pipeline-trace.py TRACE.jsonl`
for wall-time and work accounting. Add `--chrome-trace TIMELINE.json`
for the interactive timeline. On Linux,
`sample-pipeline-resources.py PID GPU_SYSFS_PATH` emits a separate
process-tree and device resource stream. Device-wide VRAM and busy
samples include activity outside the run. Process I/O counters and RSS
are snapshots, and short-lived workers can fall between samples.

### Optional discovery development controls

Leave these settings absent for the ordinary control. In the runtime YAML under
`discovery`, use `stop_after` with one of `isolation`, `pruning`, `archive`,
`prediction`, `anomaly` or `selection`. A stop returns before manual export.
Remove the stop or advance it to continue. Set `resume_isolation: true` to look
up compatible group probes before scheduling remaining work. Provider learning
and baseline preparation still run. Existing derived caches follow their own
dependency keys. A pinned `resume_measured_frontier_sha256` skips earlier
stages and permits only the selection stop or normal interactive review.

Enable `trace_decisions: true` for validation events or
`deduplicate_validation_maps: true` to try equivalent validated maps before
dispatch. Forced fresh scores conflict with explicit reuse.

For a CPU proposal report on the migrated Qwen4 selection, pin the measured
frontier, use `stop_after: selection` and supply `local_subdivision` with
`parent_evidence` (unspaced winner SHA-256), `donor_evidence` (different
measured SHA-256), `group` (exact registry name), and positive
`layers_per_band`. Optional positive `max_proposals` and
`stop_after_flat_bands` bound this report only. The enclosing pipeline can
still perform preparation. See [scope and costs](research/mqe038.md).

## Incremental Qwen4 discovery

[Walk through adaptive grouping](../wiki/docs/Adaptive-Grouping.md) before enabling these stages. The optional `max_new_requests` applies per invocation across enabled increments.

Merge these keys into the existing discovery section of a reviewed NVFP4 profile. Keep the same source, provider pins, calibration, exact Engram names, inventory and reference.

```yaml
discovery:
  resume_isolation: true
  deduplicate_validation_maps: true
  trace_decisions: true
  incremental:
    native_fidelity: true
    adaptive_groups: true
    expanded_exploration: true
    rank_by_evidence: true
```

The incremental switches are opt-in. Leave them off for ordinary discovery. Evidence ranking changes local ordering. An optional max_new_requests bounds fresh requests across enabled increments. Omit it for uncapped work. Keep the historical A0 archive separate. Never supply its digest as a corrected A1 checkpoint. See [the stage guide](research/mqe039.md).

### Adaptive search and restart

With rank_by_evidence enabled, local search reprioritizes proposals against measured gaps. It uses the existing neighbor spacing setting to limit refinement of low-contrast splits. Turning ranking off preserves direct role order. Native, adaptive and expanded exploration remain independent. The optional fresh request limit applies per invocation. A restart checks retained compatible scores first. Keep the same profile, evaluation logs and inventory. Do not switch to resume_measured_frontier_sha256 for incremental replay. The archived frontier alone omits historical validation misses and can change near-miss seeds. Resume the ordinary profile so those decisions can be recomputed. The ordinary fallback, anomaly and synergy settings remain independent. Rescue and restoration run only when configured.

Before approving output, compare the recorded stages. Reopening the same profile can recalculate cheap decisions. A local recipe carries its own identity even if it has the same parent as another selection. See [the CPU review](research/mqe039.md#mqe-040-review).

### Interpreting the mixed Qwen4 reference

The reviewed mixed NVIDIA checkpoint displays as Native-NVFP4 in the final table. Older benchmark paths can still say BF16. Keep those paths intact for evidence reuse. Adaptive grouping can now carry the measured parent’s unchanged F32 SSM alpha entries. This can open additional expert comparisons and increase scoring time when incremental discovery is enabled. See [the audit](research/mqe042.md) for the exact boundary and spacing example.

### Parent-relative discovery on retained graphs

Set this only for a campaign with a registered native source, exact component policy and compatible selected-graph measurements. The default remains off. On a reviewed inactive MTP route, supply the actual evaluator toolchain SHA-256. A pinned measured frontier can feed this branch because it uses measured maps directly, without near-miss state from earlier selectors.

```yaml
discovery:
  incremental:
    parent_relative: true
    native_fidelity: true
    adaptive_groups: true
    expanded_exploration: true
    reviewed_inactive_evaluator_sha256: "<reviewed evaluator digest>"
    # Optional detached index with extended.json and exact plan, log and position receipts
    # reuse_observations: /absolute/path/to/reuse.json
```

A2 restores native component choices on measured carriers. A3 edits individual roles and the late fifth of routed up and gate layers. A4 combines complementary donors, including a larger edit paid for by a smaller one. Only the active slots change. The planner preserves residuals, removes repeated payload choices and keeps a leading proposal per phase, role and 4 GB scored interval. An available matched contrast predicts the change from the parent. Otherwise a local measured size slope provides an uncertain estimate. Compact spacing uses scored payload bytes. Inactive MTP remains inherited and separately priced. See [carrier evidence](research/mqe044.md).
