# MagicQuant Qwen4-35B-A3B — Campaign Checkpoint, N-Gram Qualification, and Resource-Aware Discovery Assessment

## 1. Executive decision

**Preserve and checkpoint the campaign, then reassess its derived decisions.** Keep the full calibration and discovery stopped during owner review. The available evidence supports independently qualifying Engram before optimizing an accelerator release. It does not yet select a representation or show a quality cost attributable to the table alone.

The pinned loader put the table on the CPU-mapped path in both the native and stock Q4 pilot, while ROCm weight buffers contained other model tensors. In a fixed-Q4-trunk CPU plan, changing the table from Q8_0 to IQ4_NL reduced total bytes by about 9.54 GiB. That example establishes a meaningful file-size difference and a potential objective mismatch. It supplies no measured gain in accelerator capacity or speed and no isolated fidelity result.

Recommend a bounded qualification stage with BF16 as the high-fidelity control and Q8_0 as the first challenger, then a fixed, exact table payload if justified. Keep absolute fidelity anchored to the original BF16. Publish the storage, host and accelerator consequences independently. Do not change the production objective before testing this comparison.

## 2. Campaign checkpoint and recovery

The guarded serial calibration stopped at the owner's requested boundary. All 898 completed chunks were retained out of 2,936, or 30.6%. Resume begins with human-numbered chunk 899 at zero-based offset 898. The saved cumulative GGUF is 389,519,040 bytes. The latest checksum was verified for this assessment. The driver, transition monitor and pipeline were stopped at inspection. The read-only console may remain open.

| Workstream | Completed | Pending |
| --- | --- | --- |
| Native construction | BF16 GGUF and F16 vision projector produced and identified | No reconversion required if identity is unchanged |
| Runtime pilot | One physical stock Q4_K_M GGUF, short native and stock text scoring, native self-comparison, short imatrix smoke | No release-grade comparable panel |
| Campaign calibration | 898 complete 512-token chunks and ordered markers | 2,038 chunks; no canonical complete imatrix |
| Donor and discovery | Six donor recipes registered in preflight | On-demand donor rebuilds, campaign benchmarks and isolation |
| Selection and release | No campaign benchmark or learning rows, predictions, survivors, or model exports | All downstream work and release README |

The guarded driver last advanced at roughly 75–100 chunks/hour across different cooldown and I/O settings. Remaining calibration alone is roughly 20–27 running hours if that range holds. This excludes pauses, discovery and exports. The campaign is not simply waiting for a final quantization. Database counts and current job state are in the companion receipts.

The initial host snapshot showed 69 GiB available RAM, 93 GiB of swap already occupied, 136 GiB free on root and 387 GiB free on world7. Ten-second CPU-some pressure was 0.02%, memory-full 0.03% and I/O-full 0.00%. Display GPU busy was 20% and the non-display GPU was idle. During the bounded test the supervisor sampled at least 68.6 GiB available RAM and 24.9 GiB free on the probe GPU.

No pre-existing job was interrupted by this assessment. No campaign evidence was deleted. Old stop events include the initial automatic dual-GPU run near VRAM exhaustion, host pressure during attempts at continuous BF16 calibration, and paging spikes between or during checkpoint saves. A 64 MB/s write limit and successive low-pressure readings between segments reduced exposure. Earlier qualifying segments and partial or failed attempts remain historical. The transition gate cannot start because there is no final receipt and the paired driver and handoff have exited.

## 3. Preparation and exact provenance

Repository magiccodingman/MagicQuant, branch codex/qwen4-preparation, code head eea609cce264bc98bcc159d34060cf06737bbf51. At entry the worktree already contained an uncommitted research index edit and preliminary note. This assessment adds documentation only.

| Item | Identity and disposition |
| --- | --- |
| Original checkpoint | Qwen/Qwen4-35B-A3B, c06f0c19d9411aba77f8d5948f69ae825c7161cb, 33 safetensors shards |
| Native GGUF | 112,810,987,968 bytes, BF16 text with integrated draft block, generated CPU-only; separate F16 projector |
| Runtime | llama.cpp 59b716523f1ba73be12a9f0f51eb4c072b7fa523, Release, ROCm 7.2.4 amdclang++, gfx1201 |
| Local runtime patch | 8 MiB streaming split merge; IQ2_M merge matched 912 tensor payloads, about 157 MiB peak RSS for merge |
| MQ cdd1b66 | Fused-QKV and hyper-connection naming, split donor staging, prepared-source imatrix path |
| MQ 271ad2f and eea609c | Disposable donor downloads; runtime BaseQuant fallbacks for fused beta/alpha and PLE conv |
| Qualification | Release suite 268 passed, 3 opt-in skipped at 271ad2f; targeted grouping test passed at eea609c; strict config and CPU plans passed |

The SSM YAML section is not a registered runtime semantic group. The earlier YAML-only inventory counted 181 SSM matches and missed this distinction. The actual initial live grouping rejected 31 tensors. The fallback repair moved those and the other SSM-only matches to the carrier. Live recheck accepted 912 names. This correction supersedes the preliminary grouping count while preserving the original record. No dedicated Engram discovery axis was implemented.

Unsloth's six audited split GGUFs are IQ2_M, IQ3_S, Q4_K_M, Q5_K_M, Q6_K and Q8_K_XL. Upstream revision a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3 became unavailable to the live file-list API. All 12 shard digests were unchanged at the replacement pin 85a51187d937d87d799be9a10fa30732ee31432c. Complete tensor names and ordered token, type, merge and pretokenizer records matched the native file; shared-router singleton squeezes were observed. The separately downloaded drafts and provider projectors are outside recipe learning. Downloaded rehearsal weights were removed earlier at the owner's request; receipts remain. ggml-org offers stock controls; exact transport and numerical compatibility remain unverified. Exact Bartowski search returned no Qwen4 match at preliminary inspection.

## 4. Architecture, encoded assets and placement

| Component | Stored checkpoint elements |
| --- | ---: |
| Main text trunk and heads | 35,037,607,075 |
| Learned Engram table | 20,480,458,752 |
| Separately stored MTP layer | 858,624,768 |
| Vision and projector | 446,571,248 |
| Total | 56,823,261,843 |

The actual GGUF identifier is qwen4exp. The 912 text tensors span 30 recurrent Gated DeltaNet layers, 10 indexed-attention layers and integrated draft block 40. MoE has 256 routed experts, selects eight, and uses a shared expert. The advertised 3B active is not a stored-element count. Four hyper-connection streams provide residual mixing. The companion inventory also lists 334 projector tensors. PLE uses bigram and trigram hashes with eight heads each. The table is 36.3% of native text payload bytes.

| Tensor name | Shape | BF16-file type | Encoded bytes | Active grouping |
| --- | --- | --- | ---: | --- |
| per_layer_token_embd.weight | 128 × 160003584 | BF16 | 40,960,917,504 | BaseQuant |
| blk.1.ple_key.weight | 2048 × 8192 | BF16 | 33,554,432 | attn_kv |
| blk.1.ple_value.weight | 2048 × 2048 | BF16 | 8,388,608 | attn_kv |
| blk.1.ple_conv1d.weight | 4 × 8192 | BF16 | 65,536 | BaseQuant |
| blk.1.ple_norm_query.weight | 8192 | F32 | 32,768 | attn_q |
| blk.1.ple_norm_key.weight | 8192 | F32 | 32,768 | attn_kv |
| blk.1.ple_norm_conv.weight | 8192 | F32 | 32,768 | BaseQuant |

Each element count is the product of the shape dimensions. The table is large and independently placed. PLE key/value, normalization and convolution run in the layer graph with normal tensor/backend placement; no per-helper measured allocation is available. A separate PLE gate weight was not found. Ordinary token embeddings and output head are separate. Indexer projections share broad attention groups. MTP-specific names fall back to BaseQuant but other block 40 tensors may vary with standard group changes. Plain text inference ignores the draft block when MTP is off. The stock Q4 pilot GGUF header confirms the 20,480,458,752-element table uses Q5_0 and occupies 14,080,315,392 payload bytes. The bundle includes all actual Q4 tensor types and sizes. A deployment card must account for these distinctions.

## 5. What residency and quantization evidence prove

The pinned loader marks Engram lazy-readable. With lazy active, it creates a CPU buffer mapped to file data and prefetches selected row ranges, then uses GET_ROWS. File backing, virtual range and the physically resident page cache are distinct. Cold diverse row requests can hit storage; warm locality can hide it. The default AUTO policy depends on mmap/backend support, and the tested runs explicitly set lazy on. The table does not move into GPU memory merely because more repeating layers are offloaded under that tested policy. A different loader, disabled lazy mode or changed placement policy requires a new receipt.

| Existing pilot | File GiB | Engram mapped MiB | ROCm model buffer MiB |
| --- | ---: | ---: | ---: |
| Native BF16, 12 layers | 105.06 | 39,063.38 | 17,194.12 |
| Stock Q4_K_M, 12 layers | 33.60 | 13,428.04 | 5,474.82 |

Those ROCm figures are loader weight allocations, excluding runtime buffers and KV/state. Both the trunk and table changed between artifacts, so the difference cannot isolate an Engram effect. An Engram-only size change has no demonstrated dedicated VRAM saving under the tested lazy policy. It can reduce storage and may reduce host physical pages or NVMe demand. The current evidence cannot establish that those secondary benefits are meaningful on this workstation or that disk-backed lookup is universally negligible. The cautious public claim is conditional. The Engram paper is prior experimental evidence on a different setup and is not a local timing result.

| Recipe or override | Actual planned table type | Table GiB | Total GiB |
| --- | --- | ---: | ---: |
| Stock Q8_0 / Q6_K | Q8_0 / Q8_0 | 20.27 / 20.27 | 55.86 / 47.77 |
| Stock Q5_K_M / Q4_K_M | Q5_1 / Q5_0 fallback | 14.31 / 13.11 | 38.19 / 33.59 |
| Stock Q3_K_M / IQ3_S / IQ2_M | Q4_0 / IQ4_NL / IQ4_NL | 10.73 each | 26.93 / 25.47 / 22.00 |
| Q4 trunk, named IQ4_NL / Q5_1 / Q8_0 | Requested types honored | 10.73 / 14.31 / 20.27 | 31.21 / 34.78 / 40.74 |

These are quantizer plans, not new builds. The 128-column row cannot use a 256-column Q4_K or Q6_K block. Require a dry-run and emitted type for any proposed format, even when the recipe's marketing name suggests it. Native imatrix observes matrix operations, not individual GET_ROWS accesses, so it cannot stand in for a row-coverage study. Lookup ABI, kernel and placement should be verified on each intended route. Context diversity and concurrent independent artifacts can raise host and device pressure; no concurrency test was warranted on this shared workstation.

## 6. Existing discovery objective, mechanism by mechanism

| Mechanism and implementation | Where varying Engram can influence decisions |
| --- | --- |
| Baselines, anchor and group eligibility | Configured family, carrier and ceiling decide which recipes can enter. Nominal bit labels do not bound Engram or GPU bytes. Carrier assignments can vary table type across recipes; BaseQuant blocks direct table isolation. |
| Isolation and pruning | IsolationOptimizationService uses measured bytes and percentage-savings thresholds for bad trades and dominance. At fixed carrier the table normally cancels in absolute deltas, while the total denominator dilutes the percentage. Cross-carrier comparisons include table variation. Early learned-baseline pruning is disabled in the reviewed workflow; absolute KLD/PPL gates do not themselves reward bytes. |
| Candidate enumeration and predicted sizes | Compatible group rows and inherited state generate concrete recipes. RankSafeKldPredictionService and DuckDbPredictionMaterializationService use measured carrier size plus physical isolation deltas. Candidate rows can be ranked or screened by predicted bytes. Subtracting a fixed verified table preserves absolute differences, not global percent-based eligibility. |
| Rank-safe KLD and materialization | KLD fitting and order correction model quality. Size supplies separate ordering, feasibility, ceilings and window queries. A candidate can be screened before a measurement under the wrong resource axis. |
| Anomaly and synergy | AnomalyWorkflowService tests comparable twins and includes actual or predicted savings in candidate eligibility. Residual and context models are fidelity terms. Size-based eligibility and confirmation rankings upstream or downstream can change which interactions are tested. |
| Near-anchor and interior selection | PredictionGuidedHybridSelectionService gates on total size, relative growth, brackets and KLD improvement per byte. A large moving table can move the window, line and winner; a constant offset preserves slopes and absolute brackets when consistently translated. |
| Adaptive restoration and rescue | AdaptiveRestorationPlanner and IsolationRescuePlanner rank measured size/KLD trade-offs, bounded intervals and gains per byte. Changing the objective changes eligible restorations and rescues while exact recipe requests and budget logic remain reusable. |
| Measured frontier and release | MeasuredFrontierArchive and CombinationSurvivalPipelineService use file bytes/KLD dominance, spacing and curation. Absolute dominance is translation-invariant at fixed table size. Relative spacing and hard file budgets remain distinct from fit budgets. |
| Hardware scheduling | BenchmarkGpuPlanning and BenchmarkService use file bytes in NGL and worker crossover estimates. Equal file sizes can hide different offloadable tensors. Physical probes and downward fallbacks help but do not establish safe host admission or optimal placement. |

The campaign had zero measured isolation, anomaly, prediction, survivor or campaign benchmark rows at checkpoint. There is no observed pruning or winner to overturn. A retrospective comparison of file-size, accelerator-weight and Engram frontiers cannot be reconstructed from the BF16 and stock Q4 compatibility pilot as a discovery result. The CPU exact-table plan supplies an actual recipe counterexample to the assumption that file savings always imply offload savings, but it is not a measured ranking inversion. A larger file with fixed or higher-quality host table can plausibly fit the same accelerator under identical trunk placement. Add a matched pair before asserting it empirically.

## 7. Evidence reuse and numerical integrity

| Evidence | Reuse decision |
| --- | --- |
| Native GGUF, inventory, tensor rules and pinned binaries | Direct construction and metadata inputs after recorded identity checks |
| Signed continuation marker and full-dataset token coverage | Reuse the 898 completed chunks to finish equivalent BF16 calibration if the owner elects to resume; no complete imatrix exists |
| Short stock Q4 text pilot and numeric replay | Compatibility and hardware observation, pilot-scale fidelity only |
| Unsloth inventory and split merge | Recipe compatibility and payload audit; no trained/benchmarked MQ equivalents yet |
| CPU exact override plans | N-gram feasibility and estimated byte deltas, requires physical and runtime controls |
| Calibration timing, allocation logs and watchdog receipts | Hardware and scheduling observations with route and sampled pressure recorded |
| Search/selection decisions | No campaign decisions exist. Future derived prediction, eligibility and curation must be recalculated for a new resource axis |

BenchmarkEvidenceService checks construction identity, model and protected payloads, calibration, reference logits, corpus, evaluator and successful numerical execution. Reuse compatible physical results under a new objective only if those conditions still match. Keep the resource-axis version, component policy and placement estimate in derived context identity. Cache byte counts as observed fact and preserve physical measurements when discarding obsolete search decisions. Requalify topology or runtime changes even if the total bytes match.

The pilot used one 256-token chunk with a saved reference token stream and one non-display R9700 at 12 layers. Native self-KLD was -0.000001, consistent with small numerical error. Native PPL was 19.6581; Q4 standalone PPL 21.6479 and matched-reference mean KLD 0.080385. These metrics describe different quantities and do not isolate table effects or measure practical capability.

The GGUF tokenizer declares qwen4, 248320 ordered vocabulary entries, no auto BOS/EOS, tokenizer EOS 248046 and pad 248044. PLE history-reset EOS is separately 248044. The pinned graph uses prior KV token history, fills absent predecessors with the sentinel, and requires a unique owning sequence per token. Use actual ordered IDs, matched evaluated positions and chunk resets. Prefer original BF16 as absolute KLD reference. If used, identify fixed-Engram incremental reference separately. Require unchanged non-table payload hashes, type and shape audit, matching corpus and imatrix, exact evaluator and logged route. Repeat surprising or consequential results and retain outliers. Text quality, practical capability, speculative speed and vision must remain distinct claims.

## 8. Bounded qualification and resource accounting

This reassessment allows at most two serial pp128/tg16 benchmarks of the existing stock Q4 artifact, plus CPU metadata and evidence inspection. No model builds or new calibration were authorized by the local experiment budget. The non-display GPU, 12 layers, batch 128/microbatch 64, 150 seconds per invocation, no swap in the scope, 29 GiB scope ceiling and existing memory/disk/VRAM watchdog enforce the limits. The pass runs within an already used file cache. No global cache flush or deliberate cold-cache operation was attempted. Both invocations exited successfully.

| Q4 probe | Prompt tokens/s | Generation tokens/s | Wall seconds | Peak RSS (GiB) | Major faults | File system inputs |
| --- | --- | --- | --- | --- | --- | --- |
| First, uncontrolled cache | 5.24 | 5.98 | 38.40 | 7.67 | 10,918 | 29,314,896 |
| Immediate repeat | 37.98 | 11.97 | 6.32 | 7.71 | 0 | 23,392 |

The first pass incurred substantial file I/O, while the repeat was much faster on the same representation. These are whole-process counters, including CPU-resident trunk weights and initialization. GNU time's file-system inputs are block-I/O accounting, not a direct SSD or per-table byte count. Peak RSS is process-wide and excludes GPU memory. There is no PSS, direct lookup latency, controlled cold state, long-context, concurrency or cross-format timing result. Each rate has one repetition. The loader's 5,474.82 MiB ROCm weight allocation remained the same in both invocations.

Next perform a predeclared two-stage panel after owner review. First compare BF16 and Q8_0 Engram at the same balanced Q4 trunk and preferably reuse the original native reference. Build up to two variants, use serial scratch of approximately 55 GiB per variant at peak plus existing inputs, and run one matched General block on each before extending to separated General, Code and Math. Confirm exact non-table payload equality. If Q8_0 buys no meaningful host or deployment benefit or exceeds a predefined repeatability and practical-quality tolerance, retain BF16. User-set deployment budgets should determine practical materiality. If clear, repeat the pair against a high-fidelity and an aggressive trunk, adding at most four builds. Each cell should have identical MTP/PLE auxiliary assignments within its pair. Stop if the first pair is unresolved by route, pressure or identity, or the extra contexts cannot change the decision. Q6_K must not be included as a table label merely because a stock Q6 recipe exists. IQ4_NL is an optional witness only after a concrete deployment question.

For performance, capture prompt and generation separately, same fixed workload and topology, process RSS/PSS and major/minor faults, device allocations and a controlled job-local warm/cold protocol that avoids global cache maintenance. Include proc read_bytes and device I/O counters where possible. Compare multiple contexts and domain access diversity only after first-panel repeatability. A larger difference in demand-paged storage can matter if it lowers tail latency or host requirements, even when GPU weight capacity is unchanged.

## 9. Policies and smallest reusable extension

| Policy | Meaning, benefit and risk |
| --- | --- |
| A. Total file size | Straightforward storage/download frontier. Can prioritize host bytes over smaller but more useful accelerator savings. Retain historical comparability. |
| B. Qualified fixed component | Recommended for initial accelerator-oriented follow-up if the panel supports it. Tighter search and an interpretable table control. A fixed table is a constant offset for absolute file deltas. Other host/device splits, percentage thresholds, offload, caps and actual fit still need a resource axis. |
| C. Multiple frontiers | Useful for users with different storage and accelerator limits. A union of observed non-dominated points is easy once physically measured; separate searches increase cost and can produce incomparable coverage. |
| D. Explicit budgets | Best for a specific tested deployment. Requires runtime/context-specific measured estimates, guard margins and correct units. Poor estimates can falsely promise fit. |

Reuse the production source-resolved immutable mask and exact clone proof as building blocks. Add an explicit named or resolved component selector with mutually exclusive discoverable, qualified-fixed, or authoritative-immutable mode. A format selector alone would also freeze unrelated Q8 or Q6 tensors. Store the component's artifact hash, tensor names, types, shape, payloads and any runtime-required companion metadata. Define original BF16 as source of all mutable tensors. Build a qualified component once from that source, verify identity, and assemble its exact payload into each new candidate. Do not infer preservation from nominal type or use a low-precision carrier as the authoritative trunk. Keep carrier, primary and incremental evaluation references, component identity and optimization objective independent. Validate actual emitted files and reconstructible manifests.

First run resource estimates in shadow mode. Add a measured vector for total bytes, table bytes, eligible trunk bytes per layer, mapped-host estimates and route-specific observed VRAM. Separate deployment load/KV/compute overhead. Feed the selected axis consistently to size-based isolation thresholds, prediction, caps, prioritization, nonlinear selection, restoration/rescue, frontier and spacing. Group enumeration and numerical fidelity math can remain unchanged except where currently intertwined with eligibility. Update scheduler planning/admission separately. Guarded runtime probes and actual topology still decide what fits.

## 10. Publication and owner decision

A release table should show quant name, main-model encoded weights, Engram type and bytes, other serialized components, total bytes, overall and optionally incremental KLD, and **observed** GPU weight allocation and total VRAM only with the actual route. Provide prompt/generation rates, context/batch, hardware, affinity, cache state, evidence digests, practical testing and clone recipe. If storage files or sidecars are modular, include the required asset list. Distinguish empirical fit from an estimated eligible-weight budget. Attribute Unsloth recipe learning and upstream artifacts without comparing provider-native scores to MQ-reconstructed metrics as though their measurement setup were shared.

The scientific case for separately qualifying the table is strong because it is large, semantically separable and measured host-mapped under the tested route. The case for selecting Q8_0 or BF16 today is incomplete. BF16 is the conservative control, Q8_0 the first deployment challenger. Reducing the table clearly saves storage. Accelerator fit and workload-specific latency benefits are unproven for a table-only change. Reuse essentially all checkpointed calibration if its input identities and scope remain the same, plus the metadata, recipes and compatibility evidence. There is no campaign discovery work to throw away or retroactively relabel.

Keep the existing campaign checkpointed. Review the proposed exact-table panel, choose the deployment budgets and fidelity repeatability rules, then decide whether to finish calibration and pursue Policy B. Defer production redesign, broad discovery, MTP and vision claims and publication until the appropriate gates pass.

## 11. Evidence and reproduction references

Stable source references: Qwen/Qwen4-35B-A3B at c06f0c19d9411aba77f8d5948f69ae825c7161cb; llama.cpp upstream PR 33626 and pinned source 59b716523f1ba73be12a9f0f51eb4c072b7fa523; Unsloth Qwen4-35B-A3B-GGUF at 85a51187d937d87d799be9a10fa30732ee31432c; DeepSeek conditional-memory paper arXiv:2601.07372. The prior preliminary record is qwen4-preliminary.md. Source mechanisms are under src/MagicQuant/Services with grouping definitions under src/MQ.DB.

The companion archive includes the exact hashes, inventories and snapshots, guarded YAML and scripts, CPU quantizer plans, native and Q4 pilot receipts, live database counts and the bounded benchmark records. It excludes weights, user calibration text, logits and the database. The original artifacts remain on the workstation. Verify SHA256SUMS after extraction. Use the archived launch command only for reproduction in an already authorized guarded session. The repo report does not start any workload.
