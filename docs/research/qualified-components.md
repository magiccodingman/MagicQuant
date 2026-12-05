# Independent component qualification and resource-aware discovery

## Status

Development and measurement preparation. See the [mechanism audit](qualified-components-audit.md), [Qwen4 preliminary evidence](qwen4-preliminary.md), and [campaign reassessment](qwen4-resource-reassessment.md). The existing campaign remains at 898 of 2,936 calibration chunks. No canonical campaign matrix, discovery rows, survivors, export, or release-ready configuration follows from this work.

## Scientific protocol

Use authoritative BF16 Engram as the control. In a matched pair, keep the surrounding trunk byte-identical and log the render, tokenizer, ordered position and route identities. Compare the compressed candidate directly to the matched BF16 control for local KLD. Compare both against the native model for absolute KLD and report signed differences separately. The first balanced Q4 panel uses one existing pilot chunk and is development evidence only. It can reveal a measurable discrepancy and exercise the controls. It cannot establish a noise floor across domains or qualify a released representation.

Confirm repeatability and coverage with independent repetitions and block-level paired evidence before freezing strict numerical limits. The confirmatory panel must specify context and domain cells in advance. A candidate passes only when every required cell supplies compatible evidence, bounded local and tail KLD, bounded absolute KLD and perplexity increases, and practical qualification. Select the smallest passing actual payload. No storage improvement can compensate for missing or failed confirmation. Limits in unit tests are synthetic and are not publication thresholds.

The tested table is the sole tensor selected, per_layer_token_embd.weight. Its authoritative shape is 128 × 160,003,584, with 20,480,458,752 elements and 40,960,917,504 BF16 bytes. Q8_0 cells are 32 values per 34-byte block. Groups containing PLE helpers remain separate. Ordinary Q6_K is not directly supported at this row width.

## Safety and experimental requests

| Request | Budget and activation | Disposition |
| --- | --- | --- |
| Native quantizer BF16 override on stock Q4 trunk | One CPU attempt within a 29 GiB cgroup, with an admitted sequential challenger only after success | Watchdog saw sustained memory stalls and swap activity during the BF16 table. The timeout wrapper had moved the native process outside the supervised process group, so the remaining scoped quantizer was identified and killed. Partial output was removed after exit. No scoring ran. |
| Bounded streaming fixture | Existing pinned GGUF metadata and C reference quantizer, two formats on a small local fixture | Both emitted types, offsets and payload lengths validated. |
| Production exact-map Gemma wiring fixture | One CPU-only physical build with existing local authoritative and donor files, 6 GiB RAM ceiling and zero scope swap | The test uses synthetic confirmation observations to exercise wiring. The real Gemma exact-map test passed in 1 minute 18 seconds after a compile-only namespace fix. |
| Qwen4 streaming continuation | Two fixed-trunk outputs at up to 48 MiB/s with 8 MiB source blocks and writeback every 64 MiB, at most 45 minutes each, no full campaign | Each output hashes streamed tensors and verifies the emitted layout. Evaluation is conditional on matched non-component hashes and BF16 control identity. The original five-invocation non-display GPU evaluation was canceled before inference. Owner-directed production preference is physical GPU 0 only. The replacement is limited to three component-local invocations with 12 offloaded layers and lazy placement. |

A conventional LFM3 smoke was stopped once the concurrent Q8_0 stream and background writeback coincided with sustained system I/O pressure above 50%. World7 write latency briefly exceeded 16 seconds. The Q8_0 process was paused without discarding its progress, then resumed under a hysteresis gate following recovery. No GPU task had started. Later runs should serialize physical builds, pace each I/O block without accumulating elapsed-time credit, and use a pressure gate. An uncompleted LFM3 run cannot support a conventional full-pipeline claim.

The streaming script is a research fixture, not a supported conversion or deployment tool. It uses a local pinned GGUF writer and the pinned ggml C reference Q8_0 kernel. On a successful panel, the native check hashes the same BF16 table in both constructions. Header and payload accounting must be reconciled independently from the measured GPU allocation. Paired payload evidence covers all trunk tensors from one physical Q4 parent and does not justify a Q4-conventional regression on its own.

## GPU-0 disposition

The owner requested physical GPU 0 for all subsequent GPU work. The previous handoff was held until both CPU builds finished and canceled before GPU 1 evaluation. Only the display-connected GPU 0 was advertised to the new evaluator, with serial execution, 12 layers, a 12 GiB physical VRAM stop threshold, zero scope swap, and 28 GiB available-host-memory admission. The Q4 control reference and both comparisons use the same device and runtime options. Historical native-reference evidence from GPU 1 remains historical. A same-route absolute BF16 reference must be rebuilt under a separately justified budget.

## External donor header acquisition

Four HTTP 206 requests acquired at most 16 MiB per shard from Unsloth revision 85a51187d937d87d799be9a10fa30732ee31432c. Sparse header analysis recovered both full two-shard recipes with 912 unique text names each. All tokenizer fields present in donor headers matched the existing control in ordered coordinates. The prefix hashes and original shard identities are in the evidence receipt. Prefix files were removed after parsing. No full donor payload was downloaded in this step.

| Original donor | Total serialized shard bytes | Actual Engram type | Engram payload bytes |
| --- | ---: | --- | ---: |
| UD-IQ2_M | 26,612,994,336 | IQ4_NL | 11,520,258,048 |
| UD-Q8_K_XL | 62,290,657,568 | Q8_0 | 21,760,487,424 |

The Q8_K_XL recipe can contribute a Q8_0 component proposal without becoming a main-model carrier. The IQ2_M recipe supplies a lower-precision witness for a later panel. Header agreement and a nominal representation supply no proof that a local conversion reproduces the provider's exact numerical payload. The original donor maps and normalized experiment identities remain separate.

## Architectural grouping economics

A disjoint analysis of the actual Q4 pilot identifies 19,663,912,960 bytes in the MoE expert/router region, 663,230,976 in recurrent and fused-QKV tensors, 206,214,144 in hyper-connections, 26,224,640 in attention indexers, and 11,960,320 in PLE helper weights. These are encoded payload counts, including the declared architecture roles in the evidence file. The integrated draft block remains separate at 557,088,000 bytes. Ordinary inputs and outputs are separate at 286,064,640 and 417,177,600 bytes. The table alone accounts for 14,080,315,392 Q5_0 bytes.

MoE expert/router weights dominate the non-Engram payload at about 89.4%. The recurrent inventory has enough space to warrant a targeted sensitivity test before splitting BaseQuant. PLE helpers and the indexer account for much less storage, and byte count alone provides no reason to drop them into the fixed table policy or create new independent axes.

## Retrospective resource-axis replay

Reconstructed encoded payload sizes for all 912 tensors in seven stock quantizer dry-runs at llama.cpp 59b7165. Sizes use the actual planned encoded type and its block geometry. Reconciled each total to the quantizer's rounded MiB report. These figures exclude the GGUF header and padding. They are not measured runtime memory.

| Recipe | Varying Engram payload (bytes) | Fixed BF16 total payload (bytes) | Payload excluding Engram (bytes) |
| --- | ---: | ---: | ---: |
| IQ2_M | 23,625,553,408 | 53,066,212,864 | 12,105,295,360 |
| IQ3_S | 27,350,758,400 | 56,791,417,856 | 15,830,500,352 |
| Q3_K_M | 28,916,231,424 | 58,356,890,880 | 17,395,973,376 |
| Q4_K_M | 36,067,185,408 | 62,947,787,520 | 21,986,870,016 |
| Q5_K_M | 41,008,009,984 | 66,608,583,424 | 25,647,665,920 |
| Q6_K | 51,297,748,992 | 70,498,179,072 | 29,537,261,568 |
| Q8_0 | 59,982,224,896 | 79,182,654,976 | 38,221,737,472 |

All three axes preserve the same seven-recipe order in this replay. This is a negative finding for baseline reordering, limited to the tested stock plans. With fixed BF16, Q5_K_M to Q4_K_M reduces the payload by 3,660,795,904 bytes on either axis, or 5.50% of total fixed payload and 14.27% of the non-Engram payload. A 10% saving gate would differ. A univariate affine interpolation fraction is invariant to subtracting a constant from both endpoints and the query. Conditional gates using relative growth, percentages or independently defined absolute ceilings can differ. No measured KLD frontier, prediction gain, or realized discovery improvement follows from this replay.

## GPU 0 matched development measurements

The Q4 trunk stayed fixed: 911 non-component tensor payload digests matched between variants. The remaining tensor was authoritative BF16 or Q8_0 from the pinned reference kernel. The post-build inventory and every GGUF metadata key/value matched the parent, apart from the documented tensor representation. Serialized artifact bytes were 62,958,794,112 with BF16 and 43,758,364,032 with Q8_0, a difference of 19,200,430,080. Both had 21,986,870,016 bytes of other tensors and 11,006,592 bytes of header and alignment overhead.

| One identical evaluation chunk | Local mean KLD | 95th percentile KLD | Candidate PPL | Top-token agreement |
| --- | ---: | ---: | ---: | ---: |
| BF16 same-artifact replay | -0.000001 | 0.000022 | 21.963839 | 100.000% |
| Q8_0 relative to matched BF16 | 0.022743 | 0.081032 | 21.399351 | 89.764% |
| Q8_0 repeat | 0.022743 | 0.081032 | 21.399351 | 89.764% |

PPL here is computed from the live candidate logits on the same tokens; it is not absolute KLD to the native model. The saved reference uses a clipped 16-bit log-probability encoding in the pinned perplexity tool. Its residual approximation is visible in the BF16 replay. The Q8_0 signal is larger than that replay noise and repeated to the printed precision. Lower candidate PPL on this one chunk does not imply equal distributions or better practical quality. An independent 128-row evenly spaced decode found relative L2 error 0.005335 for the table slice; it does not describe runtime access frequencies. Keeping BF16 as the conservative control is defensible. Neither a lower precision nor BF16 has completed release-wide confirmation. The next panel should predeclare domains and context regimes, regenerate a same-route native reference if safety permits, and freeze strict acceptance rules before looking at held-out results.

One synthetic structured-output prompt gave the same correct answer on both variants. Observed prompt and generation rates were respectively 5.24/5.45 tokens/s for BF16 and 9.95/7.77 for Q8_0. One run per artifact with uncontrolled cache state cannot isolate a speed effect. At 12 GPU layers, both loaded 5,474.82 MiB of ROCm model weights. Engram mapped sizes were 39,063.38 MiB for BF16 and 20,752.42 MiB for Q8_0. Both explicit lazy runs reported the table on the mapped path. The practical runtime's device-accounted breakdown was about 5,715 MiB including model, 18 MiB of context and 222 MiB of compute. This process allocation excludes desktop workload. The whole GPU had at least 20,324 MiB free at sampled points during all new evaluations. Neither variant demonstrated dedicated accelerator capacity savings. See the [machine-readable development results](evidence/qwen4-component-development.json).

The two research GGUFs and six rebuildable regression GGUFs were removed after preserving the tensor maps, payload hashes, logs and metadata. The partial campaign checkpoint, authoritative GGUF and stock trunk parent remain. To rebuild, apply the pinned streaming fixture to the verified parent and authoritative source, and independently verify the resulting layouts and per-tensor receipts before scoring.

## Product contracts in this checkpoint

- A component qualification receipt carries the authoritative checkpoint, quantizer and evaluation scope digests, the frozen acceptance policy, measured alternatives, and selected exact payload identity.
- Component-only donor eligibility can yield a component proposal without yielding an eligible carrier. Normalized recipe identity binds the original donor and exact selected payload. The original learned recipe remains intact.
- The exact-map construction path can stage a qualified artifact from the original native source, reject immutable overlap and fallback, insert the qualified bytes, and re-read the output before returning its measured serialized footprint.
- Benchmark and probe commands can request a lazy policy on compatible llama.cpp versions. The request scopes plan caches and numerical evidence. Calibration remains separate, and actual runtime logs still determine observed placement.
- Existing discovery, host hardware admission, ordinary export, public model-card generation and clone workflows still need component-aware integration. No configuration enables the unfinished workflow.
- Physical evidence remains keyed by construction and actual numerical route. A different footprint objective should invalidate derived decisions independently. A fixed payload cancels in absolute deltas, while percentage thresholds and size ceilings still need the selected denominator.

Retain the partial calibration without restarting it. Full campaign admissions remain absent. A later run can reuse calibration after verification of the authoritative GGUF, corpus, grouping and segmented accumulation protocol. Existing stock and native artifacts remain controls, with their original metadata and objective labels.

## Remaining gates

Independent development and confirmation, practical checks, placement and aggregate host/accelerator admission, per-artifact objective propagation, external donor learning in the ordinary workflow, end-to-end bounded rehearsal, generated component model cards, clone and restart qualification, and a validated publication profile remain open. The current state warrants a draft and further bounded qualification.

## Qualified clone workflow integration

The clone command now accepts an artifact-level `componentQualification` receipt and a locally supplied `--qualified-component-gguf`. It checks the authoritative checkpoint, complete exact tensor map, source ownership, carrier bytes and tensor options before cleaning the output directory. Clone reuse binds the selected payload digest to the request. An emitted or reused qualified artifact carries its qualification receipt and its generated clone card reports serialized bytes excluding the component. Existing manifests omit this opt-in. This integration has contract-level test coverage. A component-aware production discovery/export run and a real end-to-end clone through the new command still require rehearsal.

## Measured frontier and resource evidence binding

A verified component footprint is bound to the same artifact hash and authoritative checkpoint as the numerical benchmark. An explicit resource-aware frontier rejects missing facts and retained size mismatches. Physical bytes stay on the original snapshot. A qualified clone's benchmark summary and card use a measured component footprint. Numerical benchmark identity stays independent of the derived resource objective.

A translated growth-window calculation keeps predicted store bounds in serialized coordinates while applying a percentage to component-excluded bytes. For a 100-byte artifact with a 34-byte verified fixed component, a 5% growth allowance gives a serialized limit of 103 bytes rather than 105. Pure dominance and gaps measured as a fraction of total span are invariant for a common fixed byte offset. The main discovery command continues to use its existing size objective until normalized construction, compatible resource evidence and pruning are connected throughout the campaign.

The measured-resource handshake was exercised on the existing Gemma CPU fixture in a bounded scope. A fresh exact-map GGUF was built, its whole artifact hash was bound to a synthetic numerical evidence envelope, and the capture path independently re-read the component payload and reconciled all byte counts. The one opt-in test passed and deleted the rebuilt GGUF. This verifies the construction-to-measurement integration and contributes no numerical fidelity evidence or Qwen4 production-run claim.

## Qualified candidate construction

Ordinary native-source candidates and existing learned-carrier rebuilds can now use the same staged payload assembly as exact-map clones. The selected component takes an anchored exact-name override ahead of ordinary quantizer selectors. All other tensors continue through the ordinary carrier path. Source ownership, emitted layout, companion options and final payload are checked before the GGUF and qualification receipt are published. The builder can be exercised independently while the main discovery command keeps its existing default and campaign launch remains gated. Normalized sample scheduling and the durable resource evidence path through pruning and prediction remain open.

The CPU-only Gemma fixture passed in a 6 GiB, zero-swap scope. It reconstructed the exact-map control, removed it, then built a standard Q8 carrier with the qualified donor component. The selected payload matched byte-for-byte and unrelated tensors used Q8_0. The fixture removed both temporary GGUFs. This demonstrates the shared construction path on one architecture and supplies no new Qwen4 fidelity measurement.

## Managed qualified-sample rehearsal

Qualified ordinary candidates now use the same scratch lease ownership and cleanup contract as other quantization samples. The bounded pipeline entry point accepts a confirmed qualification and performs one transient General measurement. It checks for an existing matching device plan and compatible reference before building the candidate, uses an existing calibration if configured, and stores the footprint alongside the numerical evidence outside the scratch lease. It leaves ordinary discovery measurements untouched. The real CPU-only Gemma fixture verifies the lease lifecycle and durable quantization log. Executing the new benchmark path for Qwen4 still requires a confirmed component and same-route native reference with valid production evidence.

### Retained rehearsal frontier

Each completed rehearsal now binds the physical footprint to the serialized benchmark metrics, artifact identity, carrier, and qualified payload. The resource-aware frontier is reconstructed from retained receipts without reopening prior GGUFs. Repeated carriers use their latest compatible observation. Evaluation cohorts remain separate when they differ in actual offload layers, evaluator or execution policy, corpus, reference, source checkpoint, or applied imatrix. A damaged metric file or incompatible footprint is surfaced as an evidence error. The offline regression covers replay against a different route and rejection of modified metrics. It creates no model weights.


## Baseline identity and calibration follow-up

The source BF16 model, the matched BF16 Engram control, the selected common payload, contextual carriers, and original provider-derived reconstructions are distinct artifacts or roles. Preserve the donor recipe and its original table type separately. The two acquired donor maps specify IQ4_NL and Q8_0 Engram, respectively. The stock Q4 pilot has Q5_0. All three differ in actual representation from a hypothetical fixed authoritative BF16 policy. Their previous file sizes and measured KLD cannot become normalized evidence merely by reinterpreting the bytes or subtracting scores. Their tensor assignments and historical observations remain useful.

A local KLD is measured directly against the identical trunk with authoritative BF16 Engram. Absolute KLD uses the original BF16 model. Main-model compression against a common component uses a high-precision trunk with that selected component, with absolute comparisons retained separately. Isolation and prediction evidence is tied to its named carrier and altered group.

Read-only inspection of the current 898/2,936 BF16 calibration checkpoint found 2,532 GGUF tensor entries with chunk size 512, the same number of stored entries as the 256-token smoke matrix. Neither has a direct `per_layer_token_embd.weight` entry. Both have input statistics for several associated PLE weights. This agrees with the pinned collector, which collects matrix multiplication inputs, including indirect MoE operations, and excludes ordinary row-read operations. These metadata observations establish coverage categories, not unchanged downstream activations.

Keep the historical checkpoint while the component policy is unselected. If retention of exact native BF16 is confirmed and the original source and corpus protocol agree, resume from the verified checkpoint. If a different table qualifies, first compare matched matrix observations using identical tokens, contexts, evaluator and layer placement. Measure per-tensor mean-square and count changes, plus MoE expert coverage, across the same ordered chunks. Then build identical mutable tensor maps with the previous and matched matrices, with the selected component fixed, and compare held-out absolute and normalized fidelity by domain. Rebuild the production matrix only after compatibility or this controlled comparison supports it.

The exact-payload identity now scopes the rehearsal's recipe and numerical evidence hashes. Matching carrier or tensor types cannot make historical unnormalized benchmark evidence eligible for normalized reuse. This change keeps the old identity path for measurements without a qualified component. It does not change the native absolute reference definition.

### Additional high-fidelity reference

A bounded physical GPU 0 run completed one 256-context General reference against the original BF16 model with four offloaded layers. It measured PPL 19.6548 and reported a 4,217.30 MiB ROCm weight allocation. The serialized logits and hash are retained. The subsequent CPU-only variant construction was stopped by the workstation guard during sustained host memory stalls and swap activity. It removed the 1,646,293,952-byte partial GGUF. No new high-fidelity component-local KLD was obtained. The reference is reusable for an identical numerical route after compatibility verification. The four-layer observation cannot be combined with the previous twelve-layer Q4 panel to isolate a compression-regime interaction. [Machine-readable follow-up](evidence/qwen4-normalization-calibration-followup.json).

### Exact reconstruction from an external recipe

The normalized external baseline builder accepts an already learned donor recipe and a confirmed component receipt. It requires a complete match to the authoritative tensor inventory, applies source-immutable assignments and the selected component to a copy of the recipe, and returns its normalized identity alongside the measured footprint. Construction reads the original native model and checks the actual emitted tensor types and selected component payload before releasing the artifact. The donor artifact itself is unnecessary after its recipe and identity have been recorded. Component-only eligibility remains insufficient for a main-model baseline.

The opt-in construction fixture now supplies an original recipe whose component type differs from the selected type and exercises this path before the ordinary carrier fixture. The local default suite compiled the path and passed; the new physical fixture was deferred while the workstation had elevated host memory pressure. External scheduling and normalized measurement ingestion in ordinary discovery remain open.

### Bounded normalized donor rehearsal

A rehearsal can now accept one complete historical donor map and an explicit built-in nominal carrier. The configuration requires both inputs and an eligible donor. The job uses the existing single-candidate admission and benchmark route, and saves the original and normalized maps before publishing its evidence receipt. Replayed measurements bind the normalized map to its carrier and exact component payload. The archive separates normalized and built-in candidates that share a nominal carrier. Regression coverage exercises that separation, rejection of modified maps, the different-route filter, and configuration rejection for component-only donors.

The CPU-only Gemma construction fixture passed in 2 minutes 31 seconds under 6 GiB with zero scope swap. It rebuilt the normalized donor and an ordinary Q8 carrier sequentially, verified the qualified payload and footprint of each, and released the two leased GGUFs while preserving quantization logs. The fixture uses synthetic qualification observations and contributes no new numerical or Qwen4 evidence. The bounded pipeline still requires a scientifically confirmed component and matching live Qwen4 numerical route.

### Replaying the isolation size gate

Early group and baseline reduction, group and baseline bad-trade pruning, KLD-only synergy review, and bad-trade diagnostics share the size-reduction calculation. The bounded rehearsal replays the same small-gain threshold against each peer's verified component-excluded footprint and physical serialized bytes, and retains both results. It leaves fidelity gates and search eligibility untouched. A regression exercises a 4-byte saving on a 120-byte artifact with a fixed 34-byte component. Serialized savings are 3.33%, below the 4% bad-trade size threshold, while component-excluded savings are 4.65%, above it. This is a synthetic policy witness. Ordinary isolation still uses its serialized measurement axis pending normalized campaign input integration.

### Split donor provenance

The rehearsal accepts a split donor identity derived from a canonical list of shard paths, lengths, and SHA-256 values. Its archive validates that identity when replaying the saved recipe. This allows a historical assignment map to retain upstream artifact identity without representing a merged derivative as the original download.

The two retained Unsloth header maps each contain the exact 912 names in the prepared authoritative GGUF. Shard digests match the historical download checksum list. Compared with the prepared GGUF, UD-IQ2_M has 41 rank differences and UD-Q8_K_XL has 40. Every difference is a shared-expert input gate encoded as a donor vector of length 2,048 and an authoritative 2,048-by-1 tensor. The actual reconstruction would retain the authoritative layout. That behavior and the requested types still require a bounded physical check before the staged maps are used as competing baselines. They are retained as component-only inputs. This metadata audit read no donor weights and produced no fidelity evidence. [Split donor evidence](evidence/qwen4-split-donor-recipes.json).

### High-fidelity self-comparison stopped by the watchdog

A single GPU 0 self-comparison reused the retained BF16 reference on the same four-layer, 256-context route. The loader again reported 4,217.30 MiB for GPU weights and a 39,063.38 MiB mapped Engram buffer. About nine seconds after launch, the watchdog stopped the scope after two consecutive elevated global memory pressure samples. Full memory pressure reached 7.95% with 75,955 MiB available host RAM and at least 22,082 MiB free on GPU 0 in the observed interval. The workload scope had zero swap allowance. Global pressure counters cannot attribute the stalls to a specific process. This run generated no KLD, weights, or logits. Matching device placement and an available-memory snapshot alone did not guarantee a stable numerical run. Preserve the prior successful reference and leave the high-fidelity comparison incomplete. [Machine-readable stop record](evidence/qwen4-high-fidelity-self-stop.json).

### Reference offload and normalized benchmark revalidation

The qualified rehearsal now admits a candidate only when its native reference evidence records the selected single GPU and an offload count observed in the loader log. The candidate uses that count directly, bypassing file-size-based NGL selection and lower-offload retries. The loader must confirm the matched route before a measurement is retained. The reference route is rechecked after execution. This is a numerical control for the bounded rehearsal. Ordinary scheduling still uses its established estimates, and its historical reference sidecars remain readable for ordinary comparisons.

Post-run evidence validation also keeps the normalized donor recipe identity that was bound at admission. Previously the transient path rebuilt validation evidence without it, which would reject a completed normalized donor measurement even when its inputs were unchanged. Tests exercise successful revalidation and rejection when the normalized identity is changed or missing.

### Bounded contextual restoration

The qualified rehearsal can request one semantic group restoration on its built-in carrier. Both the control and the restored candidate use the stock carrier. The builder resolves the group's mutable tensors, rejects a group with no effective targets, checks the emitted types, and preserves the selected fixed component. An initial fixture attempt exposed an unintended learned-carrier lookup for the restored candidate. The corrected path bypasses that lookup for both members of the pair. The evidence identity records the restoration's carrier, group and scheme. A retained comparison against the unmodified carrier appears when both belong to the same evaluation cohort. This comparison reports the difference between two KLD measurements against a common reference and the observed change in optimization bytes. It carries no claim of direct pairwise KLD or byte-identical non-target tensors.

The rerun of the guarded CPU Gemma fixture passed. It verified BF16 query projection tensor types on the restored Q8 carrier, retained unrelated Q8_0 tensors, and matched the exact component fingerprint. Both transient GGUFs were released, with logs retained. The scope had a 6 GiB hard limit and zero swap. The test establishes construction behavior and adds no Qwen4 fidelity evidence.

### Offline discovery-context replay

The bounded frontier can be rebuilt from its retained evidence using the standalone replay command. The derived context identity binds the resource objective, current observation, compatible retained measurements, and the replayed size threshold. The measurement identities remain the same when that threshold changes. A regression checks that replay is stable for the same inputs and that changing only the threshold changes the derived context while preserving the physical frontier rows. The command skips native toolchain startup and does not touch the original campaign DuckDB.

### Cross-carrier restoration transfer

The retained rehearsal now evaluates a simple cross-carrier prediction whenever there are matching measured control/restoration pairs in two built-in carriers. It applies the source pair's byte and reference-KLD differences to the target's unmodified carrier. It then reports the signed prediction error against the target restoration. The observed target result stays out of the predictor. The comparison requires a common component, corpus, reference, calibration and route, plus the same restored group and representation. It is an offline diagnostic and does not rank candidates or admit further work.

The regression's source pair adds four optimization bytes and changes reference KLD by -0.03. The transfer predicts a target of 90 bytes and 0.07 KLD, against synthetic observed values of 89 bytes and 0.08. An incompatible offload observation cannot contribute. A real four-artifact Qwen4 panel remains pending.

### Confirmation evidence admission

A qualification observation now needs its own evidence identity. Duplicate identities across context/domain cells or competing representations cannot count as independent observations. A valid out-of-bounds observation in a required cell still records a failure when other cells are missing. This prevents incomplete coverage from obscuring an observed negative result.

The proposed nine-cell coverage ledger has zero fully confirmed cells. The balanced General cell has development component-local KLD and a same-artifact repeat. The high-fidelity General cell has native logits but no completed same-route self-comparison or matched component variant. Code, math, and aggressive-context measurements remain open. Bounds are unfrozen, and no representation is selected. [Coverage ledger](evidence/qwen4-engram-confirmation-coverage.json).

### Stored-reference serialization audit

The two retained General references contain identical ordered token bytes, context 256, a vocabulary of 248,320 coordinates, and 127 evaluated positions in a single chunk. The offline decoder reproduced the balanced control's comparison-log base PPL of 21.826269 to printed precision. The native reference's stored base decoded to PPL 19.553431, compared with a live reference-generation PPL of 19.6548. Both files include floor-coded target positions. The decoded probability mass included by the pinned evaluator's log-probability cutoff averages approximately 0.99856 for the balanced control and 0.99860 for the native reference. These are sums of the decoded reference entries after the evaluator cutoff. They cannot recover unclipped probabilities or establish an error bound for KLD.

The balanced self-comparison and Q8 repeat remain the direct developmental observations. Since the candidate distributions and independent blocks were not retained, the two reference files cannot provide a paired block confidence interval or establish a confirmation threshold. Token-byte parity alone also cannot resolve the different offload routes. The audit used no GPU and saved no token IDs or logits. Reproduce with `scripts/research/audit-perplexity-reference.py` and the reference files listed by digest in the [audit receipt](evidence/qwen4-reference-serialization-audit.json).

### Context blocks from evaluator logs

The pinned evaluator logs a cumulative mean at each completed context chunk, so later rows already include earlier chunks. The offline block audit differences adjacent cumulative means and propagates the five-decimal rounding interval. It checks the chunk count, sequence order, and final summary before emitting a receipt. The rounding interval describes printed precision and supplies no statistical confidence interval.

Applied to the retained self-comparison, Q8 development observation and Q8 repeat, it recovered one context block of 127 scored positions per run. Both Q8 observations yielded a rounded block mean of 0.02274. Same-chunk repetition still supplies one corpus block. Additional independently evaluated chunks are required for a paired block analysis. The existing evaluator output can support that collection with neither a new toolchain build nor saved candidate logits. Use `scripts/research/audit-perplexity-blocks.py` and the log digests in the [block receipt](evidence/qwen4-reference-block-audit.json).

### Stabilized startup retry

A single retry of the four-layer GPU 0 native self-comparison passed a 12-second startup stability window. It reused the existing native model and reference logits. Despite stable admission, full host memory pressure reached 3.47% within six seconds of launch. The tighter 2% pressure gate stopped the process during model loading. Host available memory was 68,614 MiB and the lowest sampled GPU 0 free VRAM was 22,103 MiB. Scope swap was disabled. These global observations cannot identify another workload or isolate the exact stalled resource. They show that idle-time headroom and a stable startup window did not prevent the loading phase from crossing the workstation pressure limit.

No KLD, model, or logits were produced. The previous reference remains intact, and the scope is inactive. This retry provides no basis for raising the guard or launching a larger study unchanged. [Retry stop receipt](evidence/qwen4-high-fidelity-retry-stop.json).

### Named loader placement evidence

A completed qualified rehearsal retains the evaluator's named lazy-read statements for selected component tensors and the reported model buffer sizes by name. The placement receipt binds the observed route, artifact and benchmark to the raw evaluator log. Replay verifies the receipt and log digests after scratch cleanup. A missing named placement line is recorded as unobserved. Model buffer totals describe allocations reported by the loader and cannot attribute a specific tensor to a buffer or substitute for total VRAM or resident host memory measurements.

### Bounded scratch writer

The qualified rehearsal previously checked its artifact ceiling only at admission and after completing the staged GGUF. Both its stock and exact-map external writers now monitor the staging file at 250 ms intervals, cancel construction on an observed excess, and wait for the writer to stop before disposing of the lease. A completion check catches files written between polls. This applies to the single-artifact rehearsal path. Polling permits temporary overshoot, so it does not replace filesystem headroom or provide aggregate reservation across processes. The regression forces a writer to exceed its ceiling and verifies that the monitor waits for it to exit.

### Calibration graph and routed expert coverage

The pinned `qwen4exp.cpp` graph gathers Engram rows with `ggml_get_rows`, then feeds the gathered values into each PLE key and value projection. The gated value and history-dependent convolution are added to the residual before attention and the routed FFN. The imatrix collector skips the gather itself, samples qualifying ordinary matrix-multiply inputs, and accumulates separate input statistics and counts for each selected expert in indirect matrix multiplies. Consequently a changed table can affect PLE inputs directly and downstream activation statistics or expert routing indirectly. This is a graph dependency. Its numerical effect remains unmeasured.

In the 898-chunk partial checkpoint, each of the routed gate, up and down roles had 10,240 layer–expert slots across 40 layers. Each role had 24 unobserved slots and 127 with at most 16 recorded visits, including the unobserved slots. The one-chunk smoke matrix had 4,459 unobserved slots and 8,820 with at most 16 visits per role. The inputs and chunk sizes differ, so this comparison describes coverage and cannot isolate an Engram effect. A matched recalibration test should compare counts and activation moments at the same layer–expert coordinates, retain low-count and zero-count strata separately, and defer production calibration changes until held-out quantization results support them. [Coverage receipt](evidence/qwen4-imatrix-expert-coverage.json).

### Explicit rehearsal resource constraints

The bounded rehearsal can apply a component-excluded byte ceiling independently of the serialized artifact ceiling. The qualified payload fixes the translation between the two, so the tighter limit can be admitted and monitored before benchmarking. A synthetic test with a 34-byte fixed component, a 100-byte artifact ceiling, and a 60-byte optimization ceiling yields a 94-byte write ceiling. Candidate receipts preserve both configured limits. This is a serialized resource constraint, with hardware fit still requiring placement and runtime evidence.

### Derived Engram lookup coverage

The one-chunk General trace contains 256 text tokens, including prefill. Applying the pinned Qwen4 hash, per-head offsets, and EOS reset rules yields 4,096 row requests and 3,776 distinct rows out of 160,003,584. Those rows intersect 4,005 logical 4 KiB pages in the authoritative GGUF. The offline audit read 966,656 bytes of BF16 row payload with position reads. The page count describes the file layout and does not measure page faults, readahead, storage traffic, or resident memory.

Re-encoding those rows with the pinned Q8_0 reference codec gave a visit-weighted relative L2 error of 0.005359 and a maximum elementwise error of 0.0078125. This is a derived access-weighted encoding check against the authoritative model. It does not recover the deleted physical Q8_0 GGUF or infer model fidelity from row error. The General trace covers too little of the table to support cross-domain claims. Repeat the coverage calculation on the planned independent corpus blocks before using a similar access profile to characterize broader calibration coverage. [Lookup audit](evidence/qwen4-engram-access-audit.json).

### Sidecar construction for a lower-scratch qualification route

The pinned runtime exposes `--ple` as an alias for an extra GGUF shard. Its loader recognizes a shard containing only `per_layer_token_embd.weight` and can replace that table while mapping the original backbone file. The research fixture writer now supports `--component-only`. Synthetic BF16 and Q8_0 sidecars each contain exactly the table tensor and match the table payload digests from the corresponding merged fixture.

For Qwen4 an external Q8_0 table would use about 20.27 GiB of payload scratch instead of materializing the full native-trunk variant. It can be reused across compatible carriers, each of which must keep the same table shape, companion scale, and configuration. Before scoring, check the loader's explicit named override, table scheme, and actual offload, then establish a BF16 control and Q8_0 comparison on the same numerical route. The synthetic fixture confirms file construction only. The feasibility of loading and scoring the full model on the shared workstation remains open.

A CPU-only metadata probe against the physical authoritative GGUF verified that the pinned loader registers the named Q8_0 replacement with no duplicate tensor and no change in model parameter count. Registered weight payload bytes moved from 112,799,981,056 to 93,599,550,976, matching the expected 19,200,430,080-byte table delta exactly. The temporary test shard was sparse and allocated 4,096 bytes. The probe used the llama.cpp no-allocation path under a 2 GiB scope with zero swap and did not create an inference context. It validates loader registration and layout with the real backbone metadata. Physical table encoding, inference, and numerical qualification still require a real sidecar. [Loader receipt](evidence/qwen4-ple-loader-metadata.json).

The real CPU-only sidecar construction completed in 659 seconds. It wrote 21,760,487,584 serialized bytes on world7 and matched the Q8_0 payload digest recorded during the prior merged Q4 build. A metadata-only probe against the authoritative native backbone registered the real sidecar as the named table override. The minimum sampled host available memory was 65,042 MiB, the minimum sampled world7 free space was 667.91 GiB, and the scope exited normally. The 20.27 GiB sidecar is retained for the matched fidelity comparison. No candidate inference or calibration ran in this scope. [Physical sidecar receipt](evidence/qwen4-physical-q8-sidecar.json).

### Live sidecar load and prefetch hypothesis

The single GPU 0 sidecar comparison reached the live loader. It logged the specific Engram override and enabled lazy reads for the named Q8_0 table. The watchdog stopped the model during loading before the loader reported its actual offload count or emitted KLD. Host full memory pressure reached 2.91% with 65,956 MiB available host memory and at least 26,322 MiB free GPU 0 VRAM at sampled points. No output weights or logits were written. [Live load stop receipt](evidence/qwen4-sidecar-live-load-stop.json).

The pinned mmap implementation sets Linux `MAP_POPULATE` on a prefetched file mapping with no lazy ranges. The replacement table's lazy range belongs to its sidecar file. The original table descriptor is removed when registering the override, so the original backbone can lose the lazy range that prevented population of its entire mapping. This can include the original table bytes even though no tensor reads need them. This source-based mechanism is consistent with the stop during loading. It does not establish causality from the global watchdog counters. A follow-up should exempt superseded tensor ranges from eager prefetch while preserving their unused status, or evaluate an explicit no-prefetch mmap mode with matched controls. Repeating the same route unchanged would not resolve this issue.

### Opt-in mmap experiment

A scoped llama.cpp patch adds `LLAMA_MMAP_NO_PREFETCH=1` to suppress eager population of mapped files while preserving the mapper and lazy reads. Under the patched toolchain, a bounded native reference attempt on physical GPU 0 confirmed that eager prefetch was disabled and loaded four GPU layers. The watchdog then stopped the run at 2.76% global full memory pressure, before scoring. The empty reference output was removed. This suggests eager mmap prefetch can be separated from the observed load failure. It does not establish that the remaining inference phase is safe under the current workstation workload.

The patch and stop receipt are retained for research. The prior active binaries were restored so the original campaign's evaluator identities remain intact. The opt-in binary set is archived separately for reproducibility. A successful new reference on the patched route is needed before comparing the sidecar under that route. [Stop receipt](evidence/qwen4-no-prefetch-reference-stop.json).

### Balanced sidecar reproduction

With the retained Q4 carrier, the physical Q8_0 sidecar completed a matched General comparison on GPU 0 with 12 offloaded layers. Its component-local mean KLD of 0.022743, p95 KLD of 0.081032, PPL of 21.399351, and top-token agreement of 89.764% match the earlier merged Q4/Q8 comparison at printed precision. The loader confirmed the named override and lazy reads. It reported 5,474.82 MiB of GPU weights, and the watchdog sampled at least 20,241 MiB of globally free GPU 0 VRAM. The initial admission following the carrier checksum read was refused without launching inference. One subsequent admission and comparison completed on the same artifact. The reference and carrier passed the saved checksum checks, and no GGUF or logits were written.

This establishes the sidecar route for the balanced single-chunk developmental comparison. It does not add an independent corpus block, prove byte-for-byte equality of candidate logits, or complete high-fidelity or aggressive-context qualification. [Reproduction receipt](evidence/qwen4-balanced-sidecar-reproduction.json).

### Additional General positions and BF16 control staging

The exact BF16 sidecar attempt stopped at the 5% global full I/O pressure limit. It produced no completed control. The 595,591,328-byte partial was deleted. The earlier admission refusal launched no writer. The Q8_0 sidecar and historical BF16 reference remain available. [Construction stop receipt](evidence/qwen4-bf16-sidecar-construction-stop.json).

A separate CPU vocabulary-only check reserved four unscored 256-token blocks from the latter half of the existing local General corpus. The split starts after the first newline at or after byte 23,561. Using the pinned llama.cpp tokenizer with special-token insertion enabled and special-token parsing disabled, the original corpus and its prefix both reproduce the first 256 token IDs in the stored developmental reference. The reserved suffix blocks have different ordered token digests. This expands positions within that corpus and does not establish independence across documents, datasets, or domains. No raw token IDs or text are in the repository. The four blocks can be used in a bounded same-corpus development panel once a matched BF16 control is available. [Reserved coordinates](evidence/qwen4-general-context-reservation.json).

### Zero-copy BF16 control research route

An opt-in loader patch can import just `per_layer_token_embd.weight` from a named full-GGUF donor passed as an extra shard, ignoring that donor's other weights and suppressing eager prefetch for its mapping. It includes the earlier request-wide no-eager-prefetch option. A no-allocation CPU probe with the real Q4 carrier and authoritative donor registered 62,947,787,520 weight payload bytes, matching the earlier merged balanced BF16-Engram control. It needed no new weight file. The donor path must be the authoritative artifact with the expected tensor shape and companion scale. This is a research route and has not been integrated into ordinary cloning or benchmark identity.

The four-block reference was refused at startup before the evaluator launched. The previous active runtime binaries were restored and the research binaries retained separately. Before any new reference or candidate run, use the research toolchain for both members of the comparison and capture the named override and actual routed layer count. [Metadata and admission receipt](evidence/qwen4-zero-copy-bf16-donor.json).

### Four additional balanced General blocks

After passive admission observed a stable resource window, the zero-copy BF16 donor produced the planned four-block reference. The stored token coordinates matched all four predeclared hashes. A separate Q8_0 sidecar run used the same research library, corpus, 12 GPU 0 layers, 256-token contexts, lazy mmap and disabled eager prefetch. Both loader logs confirmed the intended named override and routed layer count. Neither job assembled duplicate weights.

Across 508 scored positions, the Q8_0 variant had component-local mean KLD 0.017613 and p95 KLD 0.056817. Its PPL was 14.169896 against 14.241921 decoded from the BF16 reference. The four approximate block means were 0.02088, 0.01586, 0.01816, and 0.01554. These observations expand balanced General development beyond one chunk. They do not measure absolute KLD or independently confirm cross-domain or cross-carrier behavior, and they do not freeze the acceptance thresholds. [Four-block receipt](evidence/qwen4-balanced-four-block-sidecar.json).

### Absolute reference capacity check

The authoritative BF16 reference attempt for the same four blocks used the balanced panel's research runtime and GPU 0 route. The native model reported a 17,194.12 MiB GPU weight buffer at 12 layers. The Q4 carrier reported 5,474.82 MiB at the same layer count. The workstation guard observed 8,346 MiB free and stopped the native run at the 12,288 MiB reserve. No new absolute reference was retained. The local balanced reference is unaffected.

A lower common offload count must be established for the authoritative reference and the corresponding new carrier comparisons. Substituting the older four-layer single-chunk reference would change both the evaluated blocks and the route. Changing the reserve to fit the twelve-layer native reference is outside this run's safety budget. [Attempt receipt](evidence/qwen4-absolute-reference-vram-stop.json).

### Matched absolute fidelity at six layers

The authoritative model completed three reserved blocks at six GPU 0 layers. The pressure guard stopped it during block four. The recovered reference contains only the three log-confirmed complete blocks, with the header count and token table shortened accordingly. Each recovered token digest matches the predeclared reservation. A synthetic test verifies recovery of a complete prefix and rejection of a shorter block. The stopped source file was released after recovery, with the new reference kept for matched evidence.

Both balanced Q4 comparisons against the recovered authoritative BF16 reference completed on the same six-layer route with 381 scored positions. With BF16 Engram, mean absolute KLD was 0.110492 and p95 was 0.342498. With Q8_0 Engram, mean absolute KLD was 0.101440 and p95 was 0.330245. The signed mean difference, Q8_0 minus BF16 Engram, was -0.009052 against the common authoritative reference. The three block means were also lower for Q8_0 on this sample. This signed difference is not direct Engram-local KLD and can reflect numerical interaction with the compressed carrier. The separate twelve-layer local test remains separate. This result is development evidence, without generalization or a release selection. [Absolute comparison receipt](evidence/qwen4-balanced-absolute-six-layers.json).

### Direct local fidelity on the matched six-layer blocks

A fresh balanced BF16-Engram reference reproduced all three token block digests from the recovered native reference. The Q8_0 sidecar was then scored directly against that balanced control on GPU 0 with six offloaded layers and the same research runtime. The mean component-local KLD was 0.018709, p95 KLD was 0.063657, and top-token agreement was 94.226%. The rounded block means were 0.02155, 0.01553, and 0.01905. The candidate live PPL matched its absolute-comparison run at the printed precision.

The same sample therefore exhibits positive direct local divergence and a -0.009052 signed change in absolute KLD against the native reference. These are different measured quantities. The result supports retaining both reference scopes when testing interactions with the compressed trunk. It remains a single-domain development sample and does not select an Engram representation. [Matched local comparison](evidence/qwen4-balanced-local-six-layers.json).

### High-fidelity trunk on the matched six-layer blocks

The research loader applied the retained Q8_0 sidecar directly to the authoritative BF16 GGUF. Its loader log identifies the sole tensor override, lazy mapping, and six GPU 0 layers. All other tensors continued to come from the authoritative trunk. The original BF16 reference prefix, suffix corpus and evaluator passed their saved checksum checks. With this trunk, the original BF16 reference is also the matched component-local control. No weight or logits files were created.

Across the same 381 General positions, mean direct Engram KLD was 0.012039 and p95 was 0.040341, compared with 0.018709 and 0.063657 in the balanced Q4 trunk. This is evidence of a larger measured Engram perturbation in the balanced trunk on this sample. The two contexts used the same blocks, evaluator and offloaded layer count. The result does not settle the aggressive regime or confirm performance across independent domains. Native BF16 with either table recorded the same 7,466.44 MiB ROCm model buffer. That allocation excludes context and compute buffers. The guarded scope completed successfully. [High-fidelity comparison receipt](evidence/qwen4-high-fidelity-local-six-layers.json).

### Aggressive carrier construction and resource limit

The pinned Q3_K_M planner reported 27,576.67 MiB, including a Q4_0 fallback for the Engram table and an F16 fallback for the narrow PLE convolution. A single guarded CPU construction with 256 MiB quantizer slabs stopped while encoding the Engram table. Full memory pressure reached 3.23% after the preceding 1.95% sample. The watchdog terminated the process, and cleanup reclaimed all 3,792,699,392 bytes of partial output. There is no aggressive measurement from this attempt. The result shows that the per-tensor buffer cap alone did not control workstation pressure during this write.

Both planned comparisons would replace the transient stock Engram payload. The next route should avoid encoding it, verify a component-separated carrier and the two real overrides with metadata-only admission, then measure under the same resource limits. Check that the base carrier cannot be evaluated with an absent or placeholder table. [Construction stop receipt](evidence/qwen4-aggressive-stock-construction-stop.json).

A separate CPU-only research quantizer build tests removal of the Engram table from the aggressive carrier. The patch limits the omission to Qwen4 Q3_K_M with a single output and no automatic size targeting. The normal quantization planner still sees the original tensor inventory and chooses the other assignments before the output skips the table. The patch leaves the active runtime checkout untouched. Before materializing a carrier, compare the dry-run tensor maps with and without omission. Before scoring, verify that the base carrier fails to load without either valid Engram input and that supplying each one yields the expected shape and placement. These build and runtime checks remain pending. [Research patch](evidence/qwen4-research-omit-engram.patch).

The isolated build completed. Paired dry runs reported identical indices, shapes, source types and target type decisions for all 911 retained tensors. The sole omitted tensor was the Engram weight, which the stock plan would have stored as Q4_0. The component-separated plan reported 16,590.09 MiB. Header and padding are additional. A physical build still needs verification against that plan and the paired loader checks. [Plan parity receipt](evidence/qwen4-aggressive-plan-parity.json).

Two startup checks for the separated carrier refused admission before the writer started, including one with a separate passive warm-up window. Both exited with status 75 and zero output bytes. A follow-up consolidates the passive wait and admission in one scope. It requires five consecutive three-second samples below the original startup memory and I/O limits, with no increase in swap-out pages, and continues with the same runtime pressure limits. [Admission refusals](evidence/qwen4-aggressive-startup-refusals.json).

The guarded CPU-only construction finished. The emitted GGUF contains 911 tensors and matches the verified plan for all names, shapes and types. Its payload is 17,395,973,376 bytes, with 17,406,979,872 bytes serialized. The metadata-only runtime rejected the carrier by itself because the Engram tensor was missing. With the retained Q8_0 sidecar the registered model payload was 39,156,460,800 bytes, and with the authoritative BF16 donor it was 58,356,890,880 bytes. Both configurations used the same carrier file. Metadata loading does not measure device allocation or score tokens. [Physical carrier receipt](evidence/qwen4-aggressive-separated-carrier.json).

### Aggressive trunk on the matched six-layer blocks

All four guarded GPU 0 requests finished. The native and aggressive BF16-Engram references matched for ordered token IDs, vocabulary, context, and the 381 evaluated positions. Direct Q8_0 Engram KLD rose to 0.069768 mean and 0.216918 p95 in Q3_K_M, versus 0.018709 and 0.063657 in the matched balanced Q4 trunk and 0.012039 and 0.040341 in the native trunk. Each carrier uses a paired BF16 control. This establishes an interaction on the measured General sample. It does not establish that every more aggressive recipe produces the same response.

The aggressive carrier's mean absolute KLD was 2.035417 with BF16 Engram and 2.033921 with Q8_0 Engram. The slight mean improvement accompanied a worse absolute p95, 5.336718 versus 5.042846. These comparisons identify a reason to preserve both tails and direct component-local results. Each aggressive run allocated 1,950.73 MiB in the ROCm model buffer. Neither variant gained accelerator weight capacity by changing Engram for this route. The high absolute divergence makes this carrier a sensitivity witness rather than a release recommendation. [Matched aggressive receipt](evidence/qwen4-aggressive-matched-six-layers.json).

### Same-route native BF16 repeatability

A native BF16 repeat completed on the same 381 General positions and six GPU 0 layers. With the checksum-verified serialized reference, the evaluator printed a mean KLD of −0.000000, p95 of 0.000024, and 100% top-token agreement. The printed perplexity-ratio uncertainty was undefined numerically. The block audit accepts that uncertainty field while still requiring finite block means. The replay estimates the resolution of this particular route and reference encoding. The Q8_0 effects in all three developmental trunks were substantially larger. Independent domains and practical confirmation remain outstanding. [Native repeatability receipt](evidence/qwen4-native-self-six-layers.json).

### Independent code diagnostic reservation

The first three Graphlib source blocks are reserved before scoring. Source, tokenizer coordinates and overlap checks against the known General development and calibration inputs are recorded. The bounded literal overlap check cannot establish pretraining independence or absence of every short repeated sequence. This single document tests transfer outside the General sample. Its results will not count as comprehensive code-domain confirmation. [Predeclared input and budget](evidence/qwen4-independent-code-reservation.json).

The code reference completed on the six-layer GPU 0 route. All three reference blocks matched the reserved coordinate digests. Two self-replay admissions refused before starting the evaluator, including a passive wait capped at 120 seconds. Q8_0 remained deferred under the sequential diagnostic plan. The 189,225,980-byte reference is retained so a later attempt can reuse it with the same corpus, toolchain and live route. There is no code fidelity result. [Reference and admission receipt](evidence/qwen4-independent-code-admission.json).

### Proposed confirmation limits after development

The measured native repeat p95 is 0.000024. The balanced and aggressive cases show that Q8_0 has clearly measurable effects, and an improved mean absolute score can coexist with a worse tail. For accelerator-oriented deployment, the tested route showed no model-buffer savings from reducing Engram. That favors a strict policy with a separate operational benefit requirement.

The proposed limits are upper bounds of 0.02 nats mean component-local KLD, 0.08 nats p95 local KLD, 0.005 nats signed absolute mean KLD increase, and 1% relative PPL increase. A mean local KLD of 0.02 bounds mean total variation by 0.10 via Pinsker's inequality and Jensen's inequality. That calibration gives the number a distributional interpretation. It does not certify equivalent capabilities. The tail limit allows some variation while requiring direct attention to outlying predictions. The absolute and PPL limits restrict additional degradation against their matched controls. These are proposed engineering tolerances for the accelerator-oriented release and must be frozen with the document set, alternatives, confidence procedure and practical criteria before independent confirmation.

Resample whole paired documents and correct the one-sided bounds across the predeclared comparisons. The three adjacent blocks in a developmental file cannot supply three independent documents. A valid result exceeding a bound can disqualify a candidate even if other cells remain missing. Missing or underpowered evidence cannot qualify it. Retain authoritative BF16 as the working default while these questions remain open. The observed aggressive Q8_0 results would exceed both proposed local limits on the development sample. The code diagnostic is also excluded from future confirmation. [Proposed machine-readable policy](evidence/qwen4-engram-confirmation-policy-proposal.json).

### Retained frontier replay across component qualifications

A shared measurement directory can contain results for multiple qualified component payloads. The replay now excludes a peer with a different payload identity even when it shares the original model, corpus, reference, imatrix policy, evaluator and live route. Previously it could abort the entire replay when that peer reached the footprint check. Evidence validation still precedes cohort filtering. A same-payload receipt with a conflicting footprint or objective still fails verification. The regression places a better-scoring different-payload record in the same directory and confirms that the original frontier and sample counts are preserved.

Qualified rehearsal records the applied imatrix identity before it constructs the candidate and checks the identity and applied policy again after measurement. A changed imatrix prevents the completed footprint receipt from being published. This guards against a persistent in-place replacement during the rehearsal. The imatrix path must remain stable throughout construction. It does not establish that the original BF16 matrix is scientifically transferable to a selected compressed Engram payload.

A later code self-replay cleared admission, loaded the intended six-layer route and stopped before a completed scoring block. Full memory pressure reached 2.43% at the guard stop with substantial host RAM and GPU VRAM still available. The evidence does not establish the cause of this global pressure. The Q8_0 request remains deferred. The scored-request ledger now includes this physical attempt. [Stop and resource receipt](evidence/qwen4-independent-code-admission.json).

### Measured resource-frontier replay across the three trunks

For each fixed Engram representation, the same three trunks remain on both the total tensor-payload and non-Engram payload frontiers. Holding the table constant preserves their size order. The percentage denominator still changes decisions. Q4_K_M to Q3_K_M saves 20.88% of non-Engram payload in either cohort, but 7.29% of total payload with BF16 Engram or 10.49% with Q8_0. A hypothetical 10% minimum saving excludes the transition only on the BF16 total-payload axis. The same six-layer route reduced the measured model buffer by 22.56%, from 2,518.97 MiB to 1,950.73 MiB. This buffer is an observed allocation under one route and excludes state and compute allocations.

The exploratory mixed-payload replay illustrates the cost of combining different Engram assignments in one objective. At the same native trunk, switching from BF16 to Q8_0 reduces the encoded table by 19,200,430,080 bytes with the same GPU weight allocation. Total payload and mean absolute KLD retain the native Q8_0 variant on the mixed frontier, while the non-Engram or observed weight-buffer objective with mean KLD drops it. For the aggressive trunk, the mean-only mixed frontier retains Q8_0 and drops BF16. Including absolute p95 retains both. These are retrospective development decisions, with the native replay's printed mean treated as zero. The mixed frontier does not replace exact-component qualification or admit Q3_K_M as a release candidate.

Reproduce by summing the measured non-Engram and Engram payloads, then retaining a row when no peer has a lower-or-equal value on every axis and a strictly lower value on at least one. Compare rows either within each fixed-payload cohort or across the explicitly mixed diagnostic inventory. The replay uses tensor payloads because the sidecar route does not emit a combined serialized GGUF for every row. [Six-artifact replay and receipt references](evidence/qwen4-matched-retrospective-frontiers.json).

The final request in the code diagnostic budget used Q8_0 after a new quiet admission window. It reused the exact code reference and used the independent General same-route repeat only as a resolution check. It did not count as code confirmation. The loader reported the exact table override and six layers. The watchdog stopped scoring before any complete block when full memory pressure reached 2.01%. The three physical requests are consumed. No KLD or capability conclusion follows for the code sample. [Code diagnostic closeout](evidence/qwen4-independent-code-admission.json).

### GPU 0 owner-review preflight

The archived preflight YAML named device index 0 while sharing an older launcher that pinned the other R9700 by ROCr UUID. The owner-review profile now points to a separate launcher whose mask selects physical GPU 0 at PCI 0000:03:00.0. A device enumeration observed one visible R9700 at runtime index 0. Strict configuration and path preflight passed without setting up the runtime. The profile retains world7 scratch and the owner's calibration dataset. This is configuration evidence only. No benchmark, calibration resume, discovery, or publication campaign was started. The previous guarded campaign and its configuration are preserved. [GPU 0 preflight receipt](evidence/qwen4-owner-review-gpu0-preflight.json).

### Qwen4 external normalized dry-run admission evidence

The pinned quantizer dry-ran both retained Unsloth tensor maps against the actual authoritative Qwen4 input metadata. Each used the original 912 tensor assignments with only Engram replaced by authoritative BF16. The original donor identity and table type remain separate. The dry runs read no weight payloads and performed no scoring. The IQ2_M plan requires an imatrix. The Q8 carrier plan completed without that requirement. These checks report the effective planned assignments and make fallback visible. They do not prove realized output layout, hash, fidelity, or compatible calibration. The two recipes remain component-only until their discovery eligibility is verified. [Dry-run receipt](evidence/qwen4-normalized-donor-plan-audit.json).

The separated research writer now accepts a Q8_0 carrier only with a complete explicit override count and BF16 requested for Engram. Apply the [exact Q8_0 extension](evidence/qwen4-research-omit-engram-exact-q8.patch) after the earlier research omission patch. Paired plans for UD-Q8_K_XL with the authoritative BF16 table verify identical retained tensor decisions. The separate trunk payload is projected at 38,642.09 MiB. One passive-admitted CPU build is budgeted at 43 GiB staged file size, twenty minutes, and the established pressure limits. It neither selects a production component nor promotes the donor to discovery eligibility. [Separated plan parity](evidence/qwen4-normalized-q8-separated-plan-parity.json).

The first separated donor construction reached source tensor 262 and staged 12,422,642,976 bytes in roughly half a minute. The watchdog stopped it at 3.02% full memory pressure and 7.14% full I/O pressure. Cleanup reclaimed the entire partial output. The decoder never allocated accelerator resources for construction. The stop occurred while converting an expert matrix, after the table was omitted. It establishes that omitting the table and capping per-tensor buffers were insufficient for this much faster Q8_0 writer. A meaningful retry would need application-level write pacing and smaller slabs. [Construction stop receipt](evidence/qwen4-normalized-q8-construction-stop.json).

The bounded donor retry uses a research-only 32 MiB/s payload-write limiter and 16 MiB quantizer slabs. The limiter applies only to the separated exact-map Q8_0 carrier in the isolated quantizer. It leaves other quantizations and the active runtime untouched. Dry-run parity again verified all 911 retained decisions. The retry keeps the 43 GiB file limit and the same live pressure limits. The 25-minute timeout allows the projected 37.74 GiB payload to be written at the lower rate. [Pacing patch](evidence/qwen4-research-pace-separated-q8-writes.patch) · [Plan parity](evidence/qwen4-normalized-q8-paced-plan-parity.json).

The paced retry reached source tensor 604 in approximately 13 minutes and wrote 26,902,657,952 bytes at a mean rate just under 32 MiB/s. It stopped on the 5% full I/O guard when full I/O pressure jumped to 6.53%. Full memory pressure was zero at the stop sample. The global I/O reading does not identify which workload caused the stall. Cleanup reclaimed the partial artifact. The metadata verification worker exited without a completed file, and no GPU scoring ran. The bounded retry budget is spent. The physical donor remains unverified and the original maps remain usable as historical inputs. [Paced stop receipt](evidence/qwen4-normalized-q8-paced-stop.json).

Run `python3 scripts/research/replay-qwen4-matched-frontiers.py docs/research/evidence` to regenerate the six-artifact replay. The command checks the common native reference, scored position count, GPU and offload count before evaluating any frontier. The saved replay regenerated byte for byte. A modified receipt with five aggressive offload layers was rejected. No GGUF or logits were opened.

A current-head repeat of the opt-in Gemma exact-map construction fixture required a fresh source conversion because the previous rebuildable GGUF was reclaimed. The startup guard refused the CPU-only scope before conversion or testing. No GGUF bytes were written. Earlier successful opt-in construction results remain associated with their recorded heads. The current-head ordinary test and GitHub CI receipts have a different scope. [Fixture admission receipt](evidence/qwen4-exact-head-cpu-fixture-admission.json).

The bounded replay now records the near-anchor growth ceiling under both byte axes. With an illustrative 116-byte anchor, 34 fixed bytes, and 4% growth allowed, the ordinary ceiling is 121 serialized bytes. The component-excluded ceiling translates back to 119 serialized bytes, excluding a 120-byte peer. The result follows from applying the same production rounding rule to the proper denominator. Live search still needs compatible normalized anchor and predicted-size identities before it can use that ceiling safely.

The continuous-window CPU fixture retry passed startup, but the guard stopped Gemma conversion when full I/O pressure reached 6.38%. The partial 1,415,934,752-byte GGUF was reclaimed. The fixture tests never started, and the bounded retry is spent. This is a workstation resource outcome and supplies no new model-compatibility result. [CPU fixture retry receipt](evidence/qwen4-exact-head-cpu-fixture-admission.json).

### Additional Engram encodings on actually referenced rows

The bounded CPU row audit used pinned GGML reference encoders and the derived Engram accesses for three General and three Graphlib contexts. Each input generated 12,288 lookups. Visit-weighted relative L2 error on General/code was 0.535%/0.537% for Q8_0, 4.263%/4.275% for Q5_0, 7.864%/7.876% for IQ4_NL, and 8.586%/8.601% for Q4_0. IQ4_NL and Q4_0 occupy the same projected payload, 11,520,258,048 bytes. IQ4_NL reduced row reconstruction error on both inputs. The IQ4_NL reference encoder here does not reconstruct Unsloth's original payload or establish its calibration choices.

The comparison includes only the referenced rows and measures encoding error. It does not measure activation drift, KLD, practical capability, or runtime lookup throughput. Q8_0 has the smallest measured encoding error among the screened compressed variants, so the row screen provides no reason to expect a less damaging low-bit candidate on these inputs. That is evidence for prioritization, not a numerical acceptance decision. No new weights or GPU work were needed. [Row-screen receipt](evidence/qwen4-engram-alternative-row-screen.json).

The same access sets give a projection for distinct 4 KiB file pages. With a page-aligned table start, General touches 11,451 BF16 pages or 11,803 Q8_0 pages. Code touches 9,654 or 9,929. Q8_0 cuts total payload by 46.88%, yet its 136-byte packed rows sometimes straddle page boundaries. The sparse sampled accesses rarely benefit from packing more adjacent rows together. Across every possible 32-byte-aligned table start, the projected BF16 and Q8_0 page-count ranges overlap. The actual native BF16 offset falls within its projected range. This rules out treating table size as a proportional proxy for page demand on these samples. It does not measure faults, cache hits, read amplification, or throughput. [Page projection and assumptions](evidence/qwen4-engram-page-projection.json).

### Retained runtime observations on the common route

Across the matched six-layer General evaluations, BF16 and Q8_0 Engram allocated the same GPU weight buffer within each trunk. Measured prompt throughput was 6.50/19.28 tokens/s for native BF16 with BF16/Q8_0 Engram, 17.99/15.30 for the balanced trunk, and 72.30/70.63 for the aggressive trunk. These were separate sequential evaluations. The native BF16 self-replay happened later than the native Q8_0 observation. Residence, storage traffic, and workload interference were not controlled. The sign of the apparent throughput effect differs across available cases. The observations do not isolate a causal Engram speed effect. CLI breakdowns retain distinct weight, context and compute allocations, while the watchdog reports globally free VRAM. Host model mappings in the CLI breakdown do not establish RSS or PSS. No new inference was launched for this analysis. [Matched runtime receipt](evidence/qwen4-matched-runtime-observations.json).

### Bounded mapped-page storage probe

A CPU-only probe sampled the same 64 accessed row indices from the native BF16 table and the Q8_0 sidecar. It mapped only the intersecting 4 KiB pages, used a random-access advisory hint on those mappings, and recorded page residency, process fault counters and process storage I/O. No cache was evicted. The BF16 format's 70 mapped pages were already in cache. The first touches produced 70 minor faults, no major faults, and no additional process storage reads. The Q8_0 format's 69 mapped pages were initially uncached. First touches produced 69 major faults and 290,816 bytes of process storage reads. Immediate repeats had zero major faults and zero additional reads on both formats.

The initially cached and uncached conditions were naturally different, so first-touch duration is not a performance comparison between encodings. Sparse uncached mapped lookups can incur actual storage I/O under suitable conditions, while the same pages can avoid those reads after reuse. The process test does not execute the llama.cpp graph or measure inference throughput. [Mapped-page probe and budget](evidence/qwen4-engram-mapped-page-probe.json).

### Matched calibration diagnostic admission

The pinned imatrix collector accepts the same extra-shard option as the evaluator. A bounded diagnostic used the first chunk of a byte-preserved prefix of the owner's existing calibration export, with the authoritative native trunk, 256 context and six requested GPU 0 layers. The collector started processing the chunk. The watchdog stopped it at 2.04% full memory pressure before a matrix was written, so the Q8_0 request was deferred. The log did not print the actual layer count. Future attempts should enable verbose loader diagnostics to verify that route. The temporary text prefix was released after retaining its digest. There is no measured downstream activation comparison from this attempt. The original partial BF16 matrix remains the historical calibration checkpoint. [Calibrator stop receipt](evidence/qwen4-matched-calibration-stop.json).

The paired imatrix analyzer separates changed expert visit counts, newly observed or lost expert slots, and mean-square activation drift for slots observed in both files. It divides accumulated squares by the corresponding visit count and refuses mismatched GGUF collection metadata or tensor shapes. A small generated fixture verified the counts and normalized difference, and rejected a changed context chunk size. Run `python3 scripts/research/compare-imatrix-pair.py BF16.gguf CANDIDATE.gguf` with the pinned GGUF package. Provide independent evidence for exact corpus bytes, matching numerical route and component identities before interpreting the output. The stopped Qwen4 control did not produce inputs for this analyzer.

### Authoritative BF16 exact-name fallback

The new source policy protects exact GGUF tensor names and recognized scale companions through ordinary construction, pruning eligibility, and clone or export validation. A synthetic GGUF check verified that protecting the Engram name left an unrelated tensor of the same type mutable and rejected a wildcard string. Evidence compatibility rejects reuse when the exact protection policy changes. The Qwen4 owner-review preflight accepted the policy with the corrected GPU 0 launcher. This provides the authoritative-immutable fallback without manufacturing a compressed-component qualification or enabling the alternative production ranking axis.

The pinned quantizer accepted the exact-name BF16 override in six paired Qwen4 dry runs, spanning Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M and IQ3_S carriers. Each plan changed only the Engram table from the stock assignment, preserving all 911 other planned tensor shapes and types. The protected table is 40,960,917,504 payload bytes in every plan. For example, the Q4_K_M plan is 21,986,870,016 bytes outside the table and 62,947,787,520 total payload bytes before GGUF overhead. The authoritative input has no separate Engram scale tensor. These plans validate the specific pinned quantizer selector, not emitted preservation or a publication configuration. [Exact-name physical planning receipt](evidence/qwen4-authoritative-bf16-fallback-plans.json).

A small CPU-only Llama GGUF regression exercised the actual pinned quantizer and MagicQuant construction path under a 6 GiB memory cap and a 120-second timeout. Its synthetic one-layer source ran normalized exact-map insertion, verified measurement-footprint capture, one contextual restoration, and ordinary exact-name source preservation. The final protected payload matched its authoritative fingerprint and an unrelated BF16 attention tensor was quantized to Q4_0. The opt-in test passed and reclaimed the staged weights. Regenerate the deterministic input with the pinned GGUF package and `scripts/research/build-tiny-preservation-fixture.py`, and use the same file as the fixture source and component donor. This exercises physical construction and provenance on a small model. It does not resolve Qwen4 fidelity or production-load validation. [Physical fixture receipt](evidence/qwen4-initiative-tiny-physical-fixture.json).

The same opt-in CPU fixture now also emits a clone manifest from the source-immutable export and reconstructs a GGUF from the manifest's exact tensor map. The test verifies the recorded excluded component bytes, source protection policy, complete tensor type map, and protected payload fingerprint after reconstruction. The focused test passed in nine seconds. The generated GGUFs and deterministic fixture input were reclaimed after verification.

### Live routing and resource coordinates

The bounded replay and ordinary discovery currently have separate entry points. The following distinctions govern adoption of the component-excluded axis in live discovery. The equivalences assume a common, verified excluded byte count across all compared artifacts and compatible numerical evidence.

| Decision | Effect of a fixed byte offset | Current integration boundary |
| --- | --- | --- |
| Strict predicted and measured dominance | Ordering and an anchor-relative absolute byte ceiling are invariant under translation. | `PredictionGuidedHybridSelectionService` compares predicted and measured serialized sizes. The comparisons can retain those coordinates once every input is normalized and verified. An external original with a different Engram payload cannot enter those comparisons as a normalized anchor. |
| Isolation small-gain pruning | The byte delta is invariant. The percentage uses the anchor size as denominator, so the decision can change. | `IsolationOptimizationService` still uses the ordinary size coordinate. The qualified archive compares both gates offline. Any live wiring must cover this gate before it suppresses requests. |
| Near-baseline search | Growth percentages change. The translated limit can still be used with a store indexed by serialized bytes. | The live selector has separate measured and predicted upper limits. Both currently use serialized growth. The qualified archive demonstrates the translated limit using compatible measured rows. |
| Measured frontier and span-based survivor spacing | Dominance and gaps expressed as fractions of a common full span are invariant. | The archive replays both axes with verified footprints. This leaves anchor protections and absolute storage limits as separate decisions. |
| Dynamic GPU layer estimate | Weight residency does not follow from a subtraction. The layer estimate also uses ratios with model bytes in the denominator. | `BenchmarkService` and `BenchmarkGpuPlanning` use serialized size relationships. Any replacement needs placement and per-layer evidence on the intended execution topology, with live allocations and numerical route confirmation. |
| Scratch and artifact limits | The fixed component still occupies disk, even when excluded from ranking. | Candidate construction budgets and reservations stay in serialized bytes. An optimization ceiling can be translated into that coordinate before applying the physical ceiling. |

The currently recorded Qwen4 results do not establish that any live resource-aware pruning decision improves a frontier. They establish that the percentage gates can differ and identify where that difference would take effect.

Qualified frontier replay records the applied imatrix identity in its derived context and identifies its bad-trade result as KLD-only. Candidate perplexity is retained, but the archive does not establish matched reference perplexity for the evaluated token positions. The ordinary combined KLD/PPL pruning rule therefore cannot be reconstructed from these receipts. Replaying this metadata does not alter physical benchmark identities or historical receipts.

The pinned comparator emits matched reference perplexity directly in its comparison summary. For example, the retained balanced-trunk Q8_0 sidecar comparison logged candidate PPL 21.399351 and reference PPL 21.826269. New benchmark receipts retain that field. Replay applies the combined bad-trade rule to the General domain when both compatible measurements report the same finite, positive reference PPL. Receipts without the field and pairs with inconsistent values retain the KLD-only assessment. This single-domain replay does not establish the ordinary campaign's multi-domain aggregate or validate live pruning.

A retrospective extraction from eight digest-verified six-layer GPU 0 General logs recovered the matched reference perplexity for each comparison. The balanced Q8_0 Engram result was 2.5343% below native BF16 reference PPL and 0.1715% below the matched BF16 Engram trunk reference. The aggressive Q8_0 Engram result was 436.3658% above native BF16 reference PPL and 1.0245% above the matched BF16 Engram trunk reference. The direct component-local KLDs were 0.018709 and 0.069768, respectively. The relatively small component-local PPL changes coexist with measurable distribution divergence. These observations use the existing General slice and do not establish cross-domain stability or transfer to normalized discovery with another reference. [Matched reference perplexity receipt](evidence/qwen4-matched-reference-perplexity.json).

Replaying older qualified samples can recover reference PPL in memory from an unambiguous summary in a comparison log authenticated by the placement receipt. Replay checks the log digest on the same bytes it parses and rejects disagreement with a stored reference PPL. Samples without a verified summary or stored value still support KLD-only replay. This recovery does not change historical files or turn component-local research runs into normalized discovery measurements.

The fixed-component construction path now verifies emitted assignments across multiple overridden groups in one artifact. The pinned quantizer passed the tiny physical CPU fixture with simultaneous BF16 attention-query and key/value restorations on a Q8_0 carrier. The qualified tensor fingerprint stayed intact, a separate mutable tensor retained Q8_0, and scratch weights were reclaimed. This covers candidate construction. The bounded pipeline configuration still admits one restoration per measurement.

The paired calibration analyzer now reports shared observed slots separately when either matrix has 16 or fewer visits, and records slots that were never visited in either matrix. The cutoff matches the historical coverage audit. Drift uses per-visit mean squares, and the report separates low-visit estimates from slots with more than 16 visits in both matrices. A synthetic matched pair verified both strata and one-sided and zero-visit counts. No new Qwen4 activation data was collected.
