# Qwen4 tensor graph cutover plan

> **Historical study.** The controls and settings here describe this experiment. For current behavior see [Tensor Graphing](../configuration.md#tensor-graphing) and [publication](../publication.md). Standalone finalist diagnostics are optional today.

MQ-014 stays paused under its historical source and database identities.
The in-place inventory of the official c93e56b revision is a separate
research artifact. Keep the historical c584822 source and its manifests for
rollback. Both source artifacts remain authoritative for their own revisions.

## Evidence mapping

| Evidence | Proposed disposition |
| --- | --- |
| Original native source and graph inventory | Keep separate source identities. Index each file in place and compare exact tensor and metadata digests. |
| Imatrix and backup | Preserve the two verified copies with SHA-256 `387d6136368570484c209d5eab79d34b852867e7e4eb3c60e96a1a5d3a346cda`. Bind them by corpus, collector and route identity. MTP coverage remains unverified. |
| BF16 Engram and protected PLE convolution | Require exact original payload hashes under either revision, including in external-derived and virtual candidates. |
| Unchanged trunk measurements | Keep the original receipts. Consider a new compatibility bridge only when effective trunk tensors, metadata and tokenizer, exact scored positions, reference identity, runtime dependencies, placement and settings are matched. |
| Revised MTP tensors | Give every revised payload its own identity. Separate any MTP-enabled evaluation from the unchanged-trunk cohort. |
| Historical merged policy and frontier decisions | Keep them historical. Recompute derived ranking and selection under the adopted objective and verified new observations. |

The prior migration study measured identical fresh trunk traces for the
revised source, with 882 unchanged tensor payloads and 30 revised MTP
payloads. All 63 metadata fields matched. That evidence supports a
candidate compatibility study under the same trunk settings. It does not
make complete GGUFs or MTP-enabled runtime behavior equivalent.

## Owner review and rollback

1. Verify the new and historical source digests and both calibration copies.
2. Back up the historical campaign with consistent SQLite and DuckDB copies
   while all campaign workers are stopped. Retain configuration, references,
   benchmark envelopes and old source lookup receipts with the snapshots.
3. Prepare a separate inventory and run-state directory. New graph
   observations bind exact payload recipes to actual runtime routes. Never
   put a virtual observation into an artifact-hash-only cache entry.
4. Qualify a native reference and representative fresh paired candidate
   routes using the updated source and intended placement. Confirm the
   protected payloads, candidate recipe, standalone metadata, exact
   evaluated coordinates and independent finalist behavior before proposing
   release use.
5. Produce a per-cohort compatibility ledger showing reused payloads,
   separately measured routes and recalculated decisions. Keep source alias
   changes and any campaign restart at the owner review boundary.
6. Roll back by pointing the original binary at its original configuration,
   source and saved database snapshots. Retain later research artifacts in
   their separate directories for comparison.

No automated conversion, merge, release or checkpoint reassignment is part
of this plan.

Configure the preservation set to include both `per_layer_token_embd.weight`
and `blk.1.ple_conv1d.weight`. Use
`discovery.exact_source_component_tensor_names: [per_layer_token_embd.weight]`
for the exclusion and lazy-placement check. The PLE convolution remains exact
and its encoded bytes count toward the main-model objective. Receipt reuse
requires a compatible component accounting policy.

## Read-only schema check

The SQLite database referenced by the paused pipeline configuration had one
model identity and zero rows in `AiBenchmarks`, `BenchmarkRuns`,
`AiBenchmarkLearnedSources`, and `ImatrixDefinitions` at the MQ-020 audit.
This is the scoped database check. Earlier qualification receipts and the
completed calibration remain separate evidence. There are no benchmark rows
in this database to migrate to the revised source. The separate graph inventory
already holds source and tensor identities. It needs its own SQLite snapshot
and a review of referenced files before any production switch.

The audit generated a consistent read-only SQLite snapshot and a machine-readable
ledger of table columns, counts, retained source identities, each revised MTP
digest, and the required numerical compatibility checks. The migration
disposition is zero automatic measurement transfers. A later approved bridge
can attach separately reviewed evidence to the new cohort without rewriting
the historical envelopes.

## Revised-source paired control

Two fresh ordinary loads and two fresh selected loads of the same revised
mixed-expert recipe produced byte-identical trace files at all 1,022 scored
positions. Mean KLD was 0.020754113176978062 against the newly scored
authoritative BF16 reference. All four runs used physical GPU 1
(`0000:18:00.0`), 18 offloaded layers, and reported lazy reads for the
authoritative BF16 Engram. The standalone control is 79,801,831,744 bytes
with SHA-256
`fe1552125519ed065fa23742906cfe7ed0d88834f801d7f4f62511ebd8c1eadb`.
Both controls and both selected runs recorded 14,142 MiB of GPU model
weights in the runtime breakdown.

The paired settings were General held-out text, 2 chunks at 1,024 context,
batch 512, microbatch 256, four CPU threads, fit off, flash attention off,
and fresh graph state. Start-to-finish runtime log durations were 124.86
and 51.47 seconds ordinary, and 128.00 and 17.47 seconds selected. The repeat
ran from warmer file caches after regression work. These durations are
observations of the panel and do not establish a selected-route speedup.

The first selected run completed physically and produced the expected
trace. A log parser incorrectly consumed a verbose timing value as KLD and
rejected it. After fixing the parser, the harness checked the original log,
placement, retained payload backing, and trace against the matched control.
It reused the verified first pair and ran the second pair independently.
The panel uses the pinned qualification runtime and does not establish
production CLI dispatch or readiness for other recipes, contexts, or
MTP-enabled inference.

## Additional revised-source qualification

The follow-up panels held the revised source and protected tensor
identities constant. Each panel compared two fresh ordinary and two fresh
selected measurements and obtained exact positional agreement.

| Recipe | Corpus | Offload | Evaluated positions | Mean KLD |
| --- | --- | ---: | ---: | ---: |
| Mixed expert map | General | 18/42 | 1,022 | 0.0207541132 |
| Mixed expert map | General | 16/42 | 1,022 | 0.0207541132 |
| Mixed expert map | Code | 18/42 | 1,022 | 0.0190229991 |
| Three alternate Q8_0 expert tensors | General | 18/42 | 1,022 | 0.0205755187 |

The two General placements used the same BF16 logits. Code used its own
fresh BF16 reference. The alternate replaced three Q6_K tensors with
Q8_0 at block 39. The other tensor entries were exact. Both production
calibration file copies still matched their recorded SHA-256 after these
panels. The [research record](tensor-graphing.md) holds route digests,
trace receipts, timings and standalone reconstruction details.

These bounded controls do not bridge old campaign rows into the revised
cohort. Ordinary CLI scoring of a revised Qwen4 anchor and campaign
cutover remain separate gates.

## Isolated ordinary-pipeline config preflight

The isolated profile in `qwen4-revised-production-preflight.o4ZQ2f`
passed `pipeline --strict-config --check-config`. Its dedicated work
directory uses links to the original inputs, a private inventory snapshot and a
verified copy of the full 2,936-by-512 imatrix. It pins physical GPU 1
and uses the measured 18-layer route for its intended bounded check.
Engram and the PLE convolution are frozen by exact name, with only
Engram excluded from the optimization size. A one-request construction
budget bounds the intended rehearsal. Config validation did not
initialize the runtime, generate reference logits or start discovery.
The isolated directories are separate from the paused MQ-014 state.

The bounded reference-only variant of the isolated CLI profile exited
successfully. It used physical GPU 1 at 18/42 offloaded layers, confirmed
lazy reads of the 39,063 MiB BF16 Engram table, and atomically retained
507,582,468 bytes of logits for two complete General chunks. This
profile used context 1,024, batch 128 and microbatch 64. The resulting
logits SHA-256 is
`853d1a36ef3316d0d700da2de3f280bbb738988b89ccefe9e3a10e8ec2e73a09`.
It is a separate reference cohort from the batch-512 paired controls.
This prepares bounded evidence and does not replace MQ-014 reference
artifacts or qualify unrestricted ordinary-discovery settings.

The retained mixed candidate was subsequently scored against these exact
CLI-generated logits in `qwen4-cli-reference-pair.ERyU4e`. Two ordinary
standalone passes and two selected-layout passes agreed exactly at all
1,022 positions on physical GPU 1 with 18 layers offloaded. Mean KLD
was 0.020699372984868687. The common positional trace SHA-256 was
`f6d3c706eb41663452f9708c55f9d67739d31933ba43feaac3af2dc8c67d0d72`.
The final result identifies the 79,801,831,744-byte standalone by SHA-256
`fe1552125519ed065fa23742906cfe7ed0d88834f801d7f4f62511ebd8c1eadb`.
This is a prepared-artifact scoring control against a production CLI
reference, with full ordinary production discovery still pending.

### MQ-021A mixed-map standalone control

The BF16-primary mixed recipe
`0073dd0f64731641a0d5ec00f7bed7ed92ea7dba38cfe08668feecbe60cda524`
matched the earlier selected recipe at every registered tensor extent.
The independently assembled standalone GGUF passed readback of all
912 tensors, including the authoritative Engram and four protected PLE
payloads. Its serialized size was 79,671,808,320 bytes and SHA-256 was
`3ec4c0b9b17663efa25c62862e484ba350336b4bff3cc4ad8be30dddf18a89cc`.

Ordinary llama-perplexity on physical GPU 1 (PCI 0000:18:00.0), with
18/42 layers offloaded and Engram lazily mapped, matched the earlier
selected graph comparison byte for byte at all 1,022 positions.
The positional SHA-256 was
`cda1fb0b5d1de6031a3965cd5c5b4c47c6c61fe6b44de5466d2e61b7e8408830`
and mean KLD was 0.020843 on the two-chunk heldout cohort. The supervisor
removed the scratch GGUF after the comparison and released its scope.

This control demonstrates recoverable standalone assembly and ordinary
scoring for the exact heldout recipe. A fresh BF16-primary selected score
and the ordinary discovery cohort still need their own successful
execution evidence. No persistent Qwen4 ranking was written.

A fresh default-BLAS BF16-primary selected run also completed. It
matched the independently assembled standalone trace byte for byte
at all 1,022 heldout positions, at the same 18-layer GPU 1 depth.
This closes the fresh selected versus standalone parity check for
the mixed recipe. The ordinary discovery benchmark still requires
its own three-domain reference scope and live rehearsal.

### Ordinary Q8 anchor preparation and isolated recovery

Header-capable ordinary startup accepted the retained calibration
under its pinned SHA-256 and coverage checks. That proves artifact
admission and does not establish MTP calibration coverage. The
invocation reused the verified revised-source inventory, resolved
912 Q8 tensor assignments, and stopped during its first native
hardware-probe build on swap-out. The native build lease was cleaned up.

An exact CPU-only dry run matched 895 retained entries, including all
five protected tensors. It left 17 block-40 Q8_0 entries. A dedicated
910,300,384-byte pack containing those 17 entries matched their
independent native encoding hashes. The 912-entry copy plan and
complete 79,193,661,760-byte standalone assembly preserve ordinary
Q8 native metadata and layout. The completed copy by itself is not a
source of benchmark truth. At the CPU-only interlock, independent
readback had verified 81 entries before severe system-wide swap-out
terminated it. No hardware-plan cache was populated from this artifact.
Retain this single recoverable standalone control until its verified
hardware and numerical roles are resolved.

### Warm header template across exact recipes

A later bounded ordinary rehearsal reused the exact Q8 anchor, then
fell back to standalone assembly when its base-only composition
encountered a warm layout cache. The two recipes shared a native
metadata sidecar. The warm lookup compared output dimensions against
the authoritative tensor dimensions and rejected a valid singleton
reshape. Commit `0c7953b` keys the cached header by native metadata
identity and exact output geometry. A cache hit still validates the
current metadata and authoritative directory bytes and calculates
padded payload bytes per recipe.

The CPU regression used one builder and one verified inventory and
alternated the Q8 and base-only recipes twice with the same sidecar.
Q8 returned 79,193,661,760 bytes and base-only returned 112,230,687,040
on both passes, matching independently verified standalones.
The recipes were identified by SHA-256 prefixes `df309abe1c76`
and `e437256d5848`, with projected metadata `e650fc5a1316`.
For reproduction, measure each recipe against the common native
sidecar in the same builder process, then repeat in the same order.
Compare measured bytes with the exact standalone file sizes. This
regression consumed no GPU time or new model quantization. Live
ordinary use of the corrected build remains a separate gate.

### Retained standalone for a fresh paired control

The corrected bounded run reached a fresh base-only selected load after
its live grouped overrides produced the exact witnessed recipe with a
different native invocation digest. Invocation identity still governs
reuse of pre-attested construction. For a fresh paired control, the
runtime can now use a retained standalone when the live composition
and witness agree on authoritative source, exact recipe and projected
metadata, and the complete retained inventory matches every effective
type, dimension, length and payload digest. The verified file identity,
GGUF directory, serialized byte count and existing repeatable paired
control remain required. The paired control still runs inference and
checks the live trace.

The focused tests cover different native syntax with equal output
identity, and reject different recipes, metadata, authorities,
toolchains and ambiguous witnesses. A separate CPU check registered the
existing independently read back base-only standalone in an isolated
inventory and resolved it through the same production verification
method. It validated the full 912-tensor inventory and exact serialized
size of 112,230,687,040 bytes, without copying the GGUF or running
inference. Register the same verified local artifact before using this
route in a subsequent live rehearsal.

### Checkpoint between selected scoring and paired control

A selected evaluation and its fresh standalone comparison can span
different resource windows. The ordinary class path saves a pending
receipt after validating the selected result and before starting
the required control. A later process can resume the control once
the live route, exact recipe, class, layout and benchmark envelope
match. It rechecks backing files, the selected log and the complete
positional trace. An existing control outcome prevents reuse of the
pending receipt. Only a passing control can publish the observation
as usable discovery evidence. Explicit fresh scoring bypasses the
pending receipt. A resumed control is recorded separately from both
a fresh selected score and a published cache hit.

The prior base-only rehearsal showed why this boundary matters.
The first exact selected measurement finished, but the paired control
would have rewritten a verified 112.23 GB standalone. The stopped
process kept its raw logs and had to repeat the selected measurement
to qualify the fresh comparison in a later window. This change
addresses that repeat work for future interrupted controls. The
new receipt remains separate from the completed inventory observation.

### Reopen an independently verified standalone for a novel control

The first distinct later isolation produced a fresh selected score.
An independent evaluation from its retained standalone subsequently
matched all 15,345 positions. The ordinary publisher still requires
its own paired control for that recipe. A fresh control can now look
up verified standalone locations by exact serialized size alongside
the existing witness lookup. It rechecks every indexed tensor and the
directory digest, fingerprints projected metadata, and requires the
current inode identity before opening a retained output. The ordinary
runtime still compares the complete ordered trace. This path avoids
reconstructing the same standalone on restart and does not confer
measurement reuse or class-witness status on the retained file.

### Reference validation on a fresh process

The three Qwen4 reference files total 39,122,090,452 bytes. At the
configured 32 MiB/s reference hash read rate, fresh-process validation
costs about 19 minutes 26 seconds of reads even when the storage is
idle. A Linux-only opt-in retains the verified digest for the exact
file identity. Missing or changed receipts use the existing full
reference hash route. This changes startup I/O only. The benchmark
still requires reference provenance, the expected SHA-256 and exact
evaluated coordinates. The file-identity check includes ctime so a
same-length edit that restores mtime still invalidates the receipt.

### Uncapped direct I/O and ordinary startup rehearsal

The workstation GPU 1 rehearsal kept 18 offloaded layers, lazy
authoritative BF16 Engram placement, evaluator, corpus and exact recipe
identities. Replacing the adaptive shim with fixed-rate direct reads
avoided the pressure-triggered sixfold slowdown. The fixed-rate class
was qualified independently before running ordinary discovery.

An uncapped direct-I/O interposer then removed the wait while retaining
exact inode selection and direct-read enforcement. The Q8 ordinary
control took 2m44s versus about 11m under fixed pacing. Its selected
control took 2m47s. The old and new traces were byte-identical over all
15,345 positions and produced PPL 6.318137 and KLD 0.021908. Q8, mixed
and base-only witnesses each produced two matching ordinary and two
matching selected observations on the uncapped route. The resulting
class identity is
`e231b4ce6baaed597c98f3741292de268f619809c35f060aa1daed4958aaf691`.
All three BF16 reference logits matched the historical file SHA-256
after ordinary-pipeline regeneration. Keep transport settings and
receipts distinct across routes.

The uncapped ordinary startup completed 11 of 11 samples in 71m16s
after reference preparation, with zero failures. A subsequent Q8-only
rehearsal allowed high-precision alternatives and raised BF16
suppression to 30% for this bounded profile. It materialized 577
predictions. The contextual anomaly scan skipped the 576 exact or BF16
rows, while the selection phases had no adjacent measured anchor pair.
The one Q8 survivor was verified on the ordinary route and exported
locally with its clone and component manifests. This demonstrates
ordinary prediction materialization, single-anchor selection and local
export. Multi-anchor physical finalist selection requires a separate
measured comparison.

### Exact-source clone card follow-up

The Qwen4 Q8 clone reconstructed and scored the exact 912-tensor assignment map. Its preservation receipt matched the original export for the authoritative BF16 Engram and four companion tensors. The clone reported KLD 0.021908 and perplexity 6.318137 on the general cohort. README generation then rejected the measured component footprint because the card checked only the independently qualified manifest policy. Clone cards now expect that footprint for either independently qualified components or exact-source preservation. A regression also checks that a missing exact-source measurement still fails validation.

The 79,193,661,760-byte temporary clone was released after preserving its recipe, benchmark, and preservation receipts and retaining the original Q8 export. The serialized files differed, so this cleanup does not establish full-file or all-tensor byte parity.

### Bounded cross-anchor selection and standalone export

The first two-anchor attempt used a four-build ceiling. Its four missing Q6_K
isolation lookups prevented projection of the staged Q6_K virtual anchor. The
selector consequently skipped cross-anchor comparisons. A continuation with
compatible restart reuse completed all twelve startup requests with four new
builds, eight reuses and no startup failures. It ranked 514 of 514 remaining
rows with two usable virtual anchors. Strict and near-anchor phases selected
no candidate under their filters. Two physical interior variants measured
0.023978 KLD, beating the 0.028878 line at that size. Eight backup requests
exceeded the six-build quota before construction. One of the two variants
survived the measured frontier together with Q8 and Q6_K.

A separate one-window, one-attempt finalist profile reused all twelve startup
requests and submitted the first interior candidate. Its evaluation cohort
required the shared route, whereas the earlier batch permitted independent GPU
topology. The restart correctly treated the different allowance as a distinct
identity. The fresh score reproduced the same artifact SHA-256, KLD and
perplexity. The artifact SHA-256 is
`182545f8f5f03ec495a46a0ce0fe5d03b3b30308cfae6e108a5a92546e196814`
for the scored interior reconstruction. Independent standalone measurements
then confirmed the same three survivors.

| Survivor | General KLD | General PPL | Serialized bytes | Bytes excluding Engram |
| --- | ---: | ---: | ---: | ---: |
| Built-in Q8_0 | 0.021908 | 6.318137 | 79,193,661,760 | 38,232,744,256 |
| Interior hybrid | 0.023978 | 6.328324 | 73,128,132,928 | 32,167,215,424 |
| Built-in Q6_K | 0.031888 | 6.341402 | 70,509,185,856 | 29,548,268,352 |

The ordinary command exited successfully after exporting the representative
interior hybrid and its README, clone manifest and component manifest. The
export verified the exact original 40,960,917,504-byte BF16 Engram payload and
four additional protected companion tensors. The clone manifest enumerates 912
resolved tensor assignments. The encoded size columns are distinct from
runtime GPU allocations. This rehearsal used the tested class, single-GPU
native route and bounded built-in anchors. It does not qualify a normalized
external baseline or persistent ranking for production use.

The post-fix ordinary clone of the representative hybrid exited successfully
and generated its README. The clone reproduced all 912 resolved assignments
and five exact protected payloads, with 73,128,132,928 serialized bytes,
KLD 0.023978 and PPL 6.328324. Its measured artifact SHA-256 matched the
independent standalone finalist observation. Reconstruction took 1,177.29
seconds and the evaluation stage took 593.74 seconds on the pinned
18-layer GPU 1 route. These are stage wall times. The temporary clone
was released after retaining the recipe, README and protected-byte and
benchmark receipts. The local hybrid export remains available.

The successful finalist invocation took 6,004.85 seconds. Independent
verification accounted for 3,379.83 seconds, export for 1,219.20 seconds
and prediction materialization for 1.67 seconds. The trace counts one
fresh discovery request and twenty reuses. Transient ordinary finalist
controls are excluded from the discovery throughput numerator. The
post-export inventory snapshot passed SQLite integrity checks with 1,542
payloads, 13 recipes and 47 observations. These counts describe the
catalog and do not measure complete residency. GPU 1 release was verified
with an inactive scope, an acquirable lock and no reported device process.

A separate sequential readback of the retained 73,128,132,928-byte
hybrid export, with unchanged file identity before and after hashing,
returned the same SHA-256 as the independent standalone finalist and
post-fix clone. The generated export, scored finalist and clone thus
shared the same serialized bytes. The clone's regenerated General
logits also matched the retained production reference digest and the
redundant 7,621,186,460-byte file was retired after verifying both
live file stamps.

### Pinned external baseline acquisition and physical score

An isolated ordinary startup learned the original UD-Q8_K_XL directory from
Unsloth revision `85a51187d937d87d799be9a10fa30732ee31432c`. The
selective reader fetched 17,825,792 bytes across two checked shards and
matched all 912 original provider type assignments. The native dry run
on the revised authority and pinned imatrix resolved every normalized
assignment. The current exact-source policy additionally kept the
PLE convolution in BF16. The retained original provider recipe and
the rebuilt native type map remain separate evidence sources.

One native build used the revised authoritative inputs, followed by
ordinary scoring with physical GPU 1 and 18 layers offloaded. The actual
artifact contained 81,491,087,680 serialized bytes, including
40,960,917,504 protected component bytes and 40,530,170,176 optimization
bytes. General KLD was 0.016511 and PPL was 6.337952 against the same
BF16 General reference used in the built-in rehearsal. This candidate had
a lower KLD than Q8, a higher PPL and a larger encoded footprint. The
quantizer took 761.93 seconds and the evaluation subprocess took 161.05
seconds. A separate learned baseline receipt holds the realized type map.

The artifact SHA-256 was
`753ea14f209ded3c68a68be34dbb9d0c68b7dfccaea7bdecbc6462a9c615d520`.
The measurement identity was
`b9ca5b73abf803da9d094f7d09a92d15d0d2a561649e75e022c9a9147f58f4e5`.
The first isolated attempt lacked the previously measured Q6_K envelope and
was canceled during redundant construction. After restoring all compatible
startup envelopes, the restarted run scored the external baseline and was
canceled at the saved-score checkpoint. It did not run external candidate
selection or export. The isolated scope, transient GGUF and three redundant
logits copies were released after preserving the receipts. No evidence was
promoted into the paused campaign.

### Scheduler lease counts

The optional `gpu.scheduler` trace now records `activeGpuLeases` and
`activeCpuLeases` at dispatch, release, queue and cancellation events.
The original `activeReservations` field counts reservation keys, so a
two-device lease contributes two and a CPU lease contributes one. Consumers
can use the new fields to integrate elapsed lease occupancy, with CPU and GPU
reported separately. Older traces keep their original field semantics.
Neither field measures GPU execution activity or the number of physically
and scientifically eligible slots. In particular, an empty ready queue does
not distinguish exhausted demand, preparation lag and unknown spare capacity.
A matched mature Qwen4 BSR remains unavailable until those intervals and a
validated matching ceiling are measured.

The batch trace records the request boundary before the optional inventory
scan and retains the post-scan inventory observation separately. The Brrr
summarizer reports how many batches have the new boundary, and keeps
historical traces readable using their post-scan boundary. The scan may
overlap progress from other work and is an observation, not an atomic
request-time inventory snapshot. Replay of the four historical finalist
batches preserved the 0.140 s median delay. An explicitly synthetic shift of
all four request boundaries back one second changed the median to 1.140 s.
These observations validate trace consumption, not Qwen4 latency at the new
instrumentation head.

### Prepared ordinary scoring window

A zero-build serial ABBA panel used the retained Q8 and interior hybrid
artifacts on physical GPU 1 at 18 offloaded layers, context 2048, identical
General reference and corpus, and uncapped direct reads. All four logs
confirmed lazy BF16 Engram. The Q8 runs took 211.77 and 123.27 seconds,
reproduced the prior ordered-position digest, and reported KLD 0.021908 and
PPL 6.318137. The hybrid runs took 126.47 and 106.34 seconds, matched each
other byte for byte across 15,345 positions, and reproduced the prior
ordinary aggregate KLD 0.023978 and PPL 6.328324. Native model buffers were
14,328.41 MiB for Q8 and 12,162.97 MiB for the hybrid. These are main model
buffer allocations, not total VRAM.

The complete prepared window was 567.90 seconds or 25.36 scores per hour,
including between-process gaps. The first Q8 run took 82.02 seconds to load
versus 40.68 seconds in its earlier exact control. The last common direct-read
marker reached 37,046,759,424 bytes in 81.35 versus 39.86 seconds. Prompt
evaluation was 117.67 versus 112.63 seconds. This attributes most of the
difference between those two runs to loading. The experiment did not control
page-cache state or other storage traffic, so the loading difference does
not establish their relative contributions. GPU release and lock
reacquisition were verified after all four processes exited. The panel
supplies an empirical prepared rate for this exact two-recipe mix. Mature
discovery BSR still requires a matched production demand window with
eligible slot-time observations and evidence that its request mix is
comparable.

The optional actionable-batch events mark when the learning-baseline queue
and the deduplicated primary queue, respectively, can dispatch candidate
evaluation. The Brrr reader matches those events to evaluation starts by
batch and unambiguous candidate identity. This separates queue supply from
earlier batch-wide work such as source preparation and isolation
deduplication. Candidate evaluation may still resolve to reuse, and a
dispatchable plan does not attest GPU capacity. The measured interval is
therefore available independently from BFE, BS, and mature BSR.

Standalone graph exports now trace writer work, verified readback, and
publication separately. The writer interval includes donor resolution and the
Python GGUF writer. The readback checks the serialized directory,
every payload, and the expected whole-artifact digest when supplied. Optional
timing leaves the same verification and atomic promotion in force.

### World7 standalone writer observation

The zero-native-launch rehearsal reached its first non-witness class control
using a pending selected observation and an exact standalone reconstruction.
Its four source files and the output shared one ext4 NVMe partition. The
writer's optional rate environment variable was absent. The 912 tensor
payloads total 101,861,387,776 bytes before container overhead. During one
six-second sample the device was 93.45–93.75% busy, with average write latency
of 245.79–249.29 ms and 88,072–101,224 kB/s of
reported reads and 92,824–93,582 kB/s of reported writes. The writer was
observed waiting on a folio. These are contemporaneous device observations,
not an isolation test of competing workloads or a universal SSD rate. At
this point the retained score still required standalone byte readback and
ordinary-PPL/KLD parity before becoming production evidence.

The live control exposed a redundant protected-payload scan immediately
after the full standalone readback. The full readback already computes
every tensor's SHA-256 and verifies it against the recipe. Graph
reconstruction now reads the protected options from the written directory
and binds its protected tensor records to the verified full-readback
digests. The usual comparison against authoritative source type, shape,
length, digest and options still runs. Native constructions still use their
independent protected-payload scan. This removes the extra 40.96 GB Engram
payload read for this graph fallback. The active control used the previous
binary, so no wall-time savings have been measured on Qwen4.

The non-witness continuation recipe `250d6b532078648c` passed the independent
ordinary control with exact positional agreement at KLD 0.021933. The
101,872,394,560-byte verified standalone consumed 1,437.81 seconds for
assembly and full readback. The interval from that readback to ordinary
dispatch was 399.85 seconds, including a 161.81-second protected-payload scan
on the previous binary. The standalone lease was reclaimed after scoring.
The protected-readback change passed a generated MXFP4/NVFP4 GGUF export
fixture with the pinned GGUF reader, including the NVFP4 scale companion and
per-tensor options. An independent payload scan of the fixture output agreed
with the new readback-derived records.

The Brrr window reader also integrates wall time with a nonempty scheduler
queue and cumulative waiter-seconds. Queue length is observed after each
scheduler transition under its lock. A terminal trace with outstanding
waiters or leases cannot supply a complete occupancy record. Queued demand
remains separate from eligible slot capacity and useful inference time.

The zero-native-launch rehearsal ended at the armed finalization checkpoint
with 12 startup, two continuation and six archival requests completed.
Its discovery lifecycle recorded nine fresh scores, 12 reuses and zero
failed requests. The archival window separately recorded five fresh and one
reused score in 1,311.92 seconds, with 1,306.09 GPU-lease seconds and a
nonempty ready queue for 1,052.14 seconds. Archive results fill historical
coverage and do not feed the current pruning decisions. The trace reports
this window separately while retaining the full discovery lifecycle.

### Matched selected archival replay

Four fresh archival recipes had complete captured native commands, verified
catalog tensor assignments, matching runtime settings, and position traces.
Their one-slot production window took 1,067.82 seconds for 13.49 scores per
hour. The independently prepared replay on the same physical GPU, runtime,
selected placement, reference, corpus and recipe order took 1,058.97 seconds
for 13.60 scores per hour. All four replayed full positional digests matched.
No native builds or GGUF outputs were produced. Production delivered 99.2%
of the observed prepared rate for this four-recipe archival window. The
absolute timing difference was 8.86 seconds, while individual scores varied
by substantially more, so it provides no precise estimate of scheduling
overhead. Storage and host conditions were observational. This is a
route-matched archival comparison. Representative mature discovery BSR,
continuous resource-feasible eligibility and native useful inference
duty cycle require separate evidence. The physical GPU 1 lock was verified
free after the replay.
