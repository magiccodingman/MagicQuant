# Qwen4 expert pack qualification

> **Historical study.** The controls and settings here describe this experiment. For current behavior see [Tensor Graphing](../configuration.md#tensor-graphing) and [publication](../publication.md). Standalone finalist diagnostics are optional today.

MQ-021 begins at `facd5633c6ecd75f895430e96236cab966efd38e`.
The authoritative revised BF16 GGUF SHA-256 is
`6e5a3a7fe8900b49380ae36909ce78b926aa0a3b74d320f2504f591949b97d7e`.
The imatrix SHA-256 is
`387d6136368570484c209d5eab79d34b852867e7e4eb3c60e96a1a5d3a346cda`.

An indexed inventory and matrix alignment audit of 912 source tensors
found 123 rank-three expert operands. All have BF16 payloads and
Q6_K-aligned row widths. The recorded counts have physical shape
`[1,256]`. Of these tensors, 114 have counts for all experts, six
in blocks 10 and 11 have one zero-count expert, and three in block
40 lack imatrix entries. These groups require distinct evidence.

The native quantizer uses one row of normalized weights per expert.
A zero-count expert in an otherwise present entry uses unit weights.
An absent entry uses a null weight pointer for formats that allow
encoding without imatrix. The rank-three pack encoder streamed
one expert at a time and reproduced Q8_0 and Q6_K payloads from
independent one-tensor native controls for both block-10 and block-40
gate tensors. Q8_0 payloads were 285,212,672 bytes and Q6_K payloads
220,200,960 bytes for each `[2048,512,256]` operand.
A two-tensor LFM3 Q6_K fixture retained the exact serialized pack
SHA-256 `f0caffdd69d54126a4f867616b712d762b83a02f00a5f2df3712d79b361025f8`.

The manually selected format and operator allowlist bounds the pack
witness. Production graph resolution still needs architecture-specific
construction admission, verified exact recipe composition against
authoritative BF16, protected component handling, and paired live
evaluation and native finalist evidence. The existing LFM3 class
does not establish these Qwen4 properties. MQ-014 remains paused.

## Metadata parser qualification

The opt-in tokenizer directory reader preserved complete metadata JSON and
the original digest for both LFM3 and revised Qwen4 using installed and
runtime-pinned gguf-py. Read duration in the ordered installed-reader
comparison changed from 10.79 s to 4.15 s for LFM3 and from
13.84 s to 4.83 s for Qwen4. The pinned comparison changed from 10.72 s
to 4.27 s and 13.36 s to 5.27 s respectively. These are isolated reader
observations on a shared machine, not pipeline speedup estimates.

Both readers agreed on small little- and big-endian fixtures and rejected
a malformed tokenizer extent and a truncated header. The accelerated
reader also rejected a sparse reference fixture whose live stat identity
changed during the read. It leaves payload verification and protected
tensor selection intact.

## Protected native plan and production boundary

A revised-source native Q8_0 dry run used the 2,936-chunk matrix and
explicit source-format overrides for `per_layer_token_embd.weight`,
`blk.1.ple_conv1d.weight`, and the block-1 PLE convolution, key and query
normalizations. The plan reported 553 changed assignments, of which
123 were expert operands and 430 were other tensors. The latter include
164 hyperconnection projections, 123 shared-expert projections, 60
dense attention and SSM inputs and outputs plus 30 combined SSM
beta/alpha projections, 44 attention projections, and embedding, PLE,
output and MTP projections. The full assignment list is preserved in
`qwen4-q8-protected-plan.json` and the invocation output in
`qwen4-q8-protected-plan.log`. This dry run also identifies operator
families whose encoding, native fallback behavior, or coordinated
placement still needs qualification for a production graph class.

A separate selected-route witness composed a new exact map by changing
only block 10's expert gate from Q8_0 to Q6_K, including the
zero-count-expert calibration case. On GPU 1 it ran at 18 offloaded
layers with the authoritative Engram CPU-mapped and lazy-read. The held-out
trace covered 1,022 evaluated positions with mean KLD
`0.02043670728152292`. Its SHA-256 is
`0faba6a2becdfdfbd4d749eb52e750085e8fb45ca7b112d479d2357073104256`.
This witness exercises the internal exact-map composition contract.
The ordinary-discovery architecture gate and the LFM3-only selected
class manifest still prevent production admission for revised Qwen4.

## Independent standalone comparison

The ordinary writer used the separately native-encoded block-10 gate
and the verified backing sources for every other assignment. Independent
readback verified the type, shape, size, and payload digest of all
tensors. The resulting 79,736,820,032-byte artifact had SHA-256
`55472ad8517e788ea717cad311fcec0980011f63ed67c58b1d453927245e50c7`.
The first scoring preflight stopped because the historical settings
digest includes the literal model path. The recovery matched the
historical command by original path, changed only the argument to the
new verified artifact, independently checked reference, corpus and
runtime identity, and scored without another write.

Both routes produced byte-identical positional traces across all
1,022 positions at 18 offloaded layers, with mean KLD
`0.02043670728152292`. This qualifies the single revised map for
the tested route and reference. The saved evidence includes the
construction receipt, both positional records, the failed preflight
and the recovery log. The disposable standalone file was removed after
direct byte comparison. The authoritative weights and backing packs
are retained for reconstruction.

| Observed work | Seconds |
| --- | ---: |
| Standalone write, metadata scan, full readback and tensor verification | 987.62 |
| Standalone recovery scoring invocation, including preflight | 139.49 |
| Selected driver scoring interval | 84.65 |
| Standalone native scoring loop | 102.95 |
| Selected native scoring loop | 53.39 |

This is a matched numerical pair. The order, backing files, residency
and workstation contention were not controlled for a speed claim. The
standalone route incurred a full artifact write and readback. The selected
scoring interval begins after its pack and evidence were available and
excludes expert encoding and installation. A production throughput
comparison needs fresh requests and a matched prepared evaluator ceiling.

The opt-in pipeline trace emits `graph.calibrated-fallback` with
`unqualified-production-architecture` when the calibrated composition
entry otherwise applies but the source architecture lies outside the
production class. When a configured Qwen4 class cannot construct a particular
candidate, the fallback trace reports `class-construction-unavailable`. The
composition span records the specific rejection, for example
`unwitnessed-native-tensor-plan`. The exact-recipe qualification route is checked
earlier and can still supply its own evidence. The class route requires
multiple source-bound, independently constructed native witnesses
and matching imatrix and toolchain provenance. The Qwen4 exact-map
pair above does not authorize class-wide admission.

## Named rank-two native encoding witnesses

A CPU-only panel selected one real revised-source tensor from each of
21 non-expert operator families in the protected native Q8_0 plan.
The two large embedding and output operators were outside this
bounded panel. It wrote a verified partial source with the original
metadata and compared ordinary native `--pure --imatrix` quantization
with the shared pack encoder. All 42 Q8_0 and Q6_K pairs matched
exactly in tensor type, shape, byte length and payload SHA-256. There
were 16 operator witnesses with matrix entries and five without.
These are exact-row payload comparisons, not a proof of a whole
model routing class. Temporary source and encoded packs were removed
after the receipts were saved.

The calibrated pack scope now admits exactly these named Qwen4
rank-two witnesses with their verified shapes in Q8_0 and Q6_K. It
retains a separate encoding contract from the expert-only policy.
Other names, shapes and formats still need their own qualification.
The production calibrated architecture gate and the execution-class
manifest remain in force. The former 430 non-expert assignments are
no longer entirely unwitnessed, but the class cannot be inferred
from one sample per operator, and the full coupled graph layout
remains outside this encoding proof.

## Full rank-two payload comparison for the protected native Q8_0 plan

The revised source contains 430 changed non-expert assignments in this
specific plan. For 416, the authoritative source payload was identical to
the prior source and a retained independent native Q8_0 control was
available. All 416 payloads matched the direct encoder byte for byte. The
remaining 14 had changed source bytes. Fresh native quantizations of a
payload-verified partial revised source matched the pack encoder for all
14. Scratch copies were removed after verification.

The two vocabulary matrices, `token_embd.weight` and `output.weight`,
have shape [2048, 248320]. The actual pack writer independently produced
both Q8_0 payloads, each 540,344,320 bytes, with matching native SHA-256.
Their conversion uses 512-row batches to limit transient FP32 expansion.
The writer still holds the encoded output allocation. This extension is
specific to the two names, shape, and Q8_0 format.

The 430/430 result is a payload comparison for one plan. Other target
types, the 123 expert assignments as a complete cohort, full coupled
layout execution, and class-wide Qwen4 admission remain separate
qualification requirements. The ordinary production gate remains LFM3.

## Complete Q8_0 payload comparison for the protected plan

MQ-021A extended the same per-tensor comparison to all 123 changed
rank-three assignments. The prior MTP revision comparison identified
120 with unchanged authoritative input bytes. For those, the direct
encoder read the revised authority in expert-sized slices and matched
the retained independent native control payload and its recorded hash.
The three changed block 40 expert matrices used new ordinary native
quantizations of a payload-verified partial revised source. All three
also matched the pack writer exactly. Temporary comparison containers
were removed after hashing.

Together with the 430 rank-two matches, this verifies 553 changed
assignments and 38,099,636,224 encoded payload bytes in the protected
Q8_0 plan. The receipt enumerates each source hash, target type, shape,
output hash and evidence origin, plus the plan, matrix, and encoder
identities. This establishes byte parity for that plan. Q6_K variants,
metadata projection, coupled loader behavior, and sufficient independent
whole-map positional controls for production admission are separate
contracts.

### Witness-gated production construction

The calibrated graph path accepts a schema 2 Qwen4 execution-class
manifest as an explicit opt-in. The ordinary native dry-run still
projects the candidate types and metadata. Before publishing any
calibrated pack, MagicQuant checks that the manifest binds the native
quantizer and imatrix and has repeatable independently scored witnesses.
The primary source and directory must match. Each changed tensor needs
one unambiguous witnessed payload for its name, type and shape. A
protected change or ambiguous payload falls back to ordinary
construction. Both newly encoded and reused payloads are checked against
the expected digest, and the completed recipe must still belong to the
execution class. The selected evaluator separately validates the live
route. The schema 1 LFM3 route keeps its existing scope.

The implementation is an admission path. A payload-only evidence file
or the single matched Qwen4 whole-map control does not satisfy the
execution-class requirements. No production class is enabled by default.

### Additional mixed-map pressure boundary

The next isolated recipe replaced block 10 expert-up and block 11
expert-down with independently matched Q6_K payloads. It checked
the preserved Engram and PLE entries before the selected load. The
selected runtime reached the two-chunk scoring loop, but the existing
guard stopped the process on sustained global memory pressure. It
reported about 84.9 GiB available RAM at stop, 6.67% global memory
full PSI (10-second average), 5.20% scope full PSI, 7.66 GiB scope
memory, zero scope swap and no scope memory-limit events. The
largest sampled VRAM use was 15,194 MiB, with at least 17,429 MiB
free. The 32,566 MiB reading was the maximum free memory, not a usage
spike. A full positional receipt and standalone comparison were
unavailable. The runtime reported 18 offloaded layers, a 14,142 MiB
device weight buffer and 507 MiB compute buffer. The recorded stop
supports investigating memory stalls and owned prefetch separately
from accelerator capacity. No class qualification
was issued from this run.

For the Qwen4 class, the first freshly scored witness and the first
freshly scored composition outside the witness set each require a
fresh ordinary score at the selected route's physical GPU and offload
depth. The control compares the complete positional record in addition
to aggregate metrics. A missing record, changed route, or differing
record suspends fresh selected class scoring. LFM3 retains the existing
aggregate control.

Without donor prefetch, the same selected recipe completed 1,022
positions at the same 18-layer route. Mean KLD was 0.020843102663645093
and selected elapsed time was 79.45 s. The comparison ran sequentially
under different system conditions, so the successful score does not
isolate prefetch as the cause of the first failure. The guard later
stopped standalone construction for sustained system I/O pressure.
At that stop memory full PSI was 0%, I/O full PSI was 7.28%
(10-second averages), and about 80.7 GiB RAM remained available.
The active writer was reading and writing roughly 55 MiB/s on the
same NVMe device. The incomplete artifact was removed. A separate
guarded control can reuse the sealed selected trace and use a different
physical output disk while checking the same payload and positional
contracts.

The I/O stop exposed a shutdown bug. A detached Python writer survived
the launcher process group. Its output name was unlinked, but the open
file retained about 39 GiB of allocation. Stopping the owned systemd
scope released the file and restored the capacity. The supervisor now
requires a dedicated scope and uses PID file descriptors to signal all
its workers, including those in separate process groups. A live user
scope test confirmed both groups received cancellation and no workers
remained. The existing pressure thresholds were unchanged.

### Native projection and primary layout discriminator

A pinned CPU-only dry run projected native metadata for the mixed
map. Supplying its explicit assignment for all 912 tensors reproduced
every type. A protected Q8_0 plan with only the two new Q6_K overrides
differed at 20 types because the historical carrier has additional
expert and MTP assignments. In both dry runs the only changed metadata
fields were the file type and the four imatrix fields. This establishes
that the native metadata sidecar is available for this source and policy.

Type agreement does not establish a production class. The isolated
mixed recipe uses the retained Q8 carrier as its primary directory.
The authoritative revised BF16 source has a different directory identity
and 41 shared-expert gate input tensors with shape [2048, 1], where
the retained Q8 carrier uses [2048]. The protected Engram and PLE
extents match precisely. Class admission binds the primary directory
and shapes, so a Q8 carrier positional witness cannot directly qualify
a recipe constructed from the BF16 primary. A native-normalized
directory and the BF16 authority need separate provenance and exact
layout controls if this route is used.

A fresh native partial-model control verified the normalization for
all 41 of these named tensors. The input pack retained [2048, 1] and
the pinned native Q8_0 run serialized [2048]. All 41 tensors remained
F32 with identical payload hashes. Production still needs to bind
the normalized graph directory to the original BF16 authority and
exercise the complete live loader on a paired map. The partial
containers were removed after retaining their receipts.

The builder can now bind a witnessed native singleton donor to its
BF16-backed recipe without replacing the primary source. The only
accepted reshape is the named shared-expert F32 gate, [2048, 1] to
[2048], with identical 8,192-byte payloads. Protected tensors,
ambiguous witnesses and unverified donor files remain ineligible.
The layout preview and standalone writer account for the projected
rank. The complete layout-only check reproduced the native-carrier
size of 79,671,808,320 bytes and its projected metadata digest.
A separate physical fixture reproduced the native serialized bytes
and rejected a changed donor payload. This qualifies the layout
mechanism, while live primary-bound class observations are still open.

A private rehearsal composed the retained mixed map with revised BF16
as its primary. All 912 effective tensor types, shapes, lengths and
payload hashes matched the earlier Q8-primary recipe. The 577
overrides preserved the five protected entries, and the resulting
layout matched the measured native projection. This is a distinct
recipe identity and requires a live positional control. It is queued
under the same GPU 1 guard.

For the full protected Q8_0 plan, the inventory audit located
size-matching registered files for 536 of 553 changed encoding
payloads and all 41 singleton aliases. The 17 missing encodings
total 910,299,136 bytes. Reconstructing and verifying that pack
avoids writing a second full carrier. File-size checks support this
inventory estimate. Live graph admission still verifies the backing
files and their encoded payload identities.

Witness-gated Qwen4 construction now searches for exact retained
payloads before encoding missing contracts. It matches name, type,
shape, length and the independently witnessed payload hash. A
verified backing stamp or payload readback is required before the
builder registers the retained bytes for the active source and
encoder contract. If no matching backing file is available it
continues through the ordinary calibrated encoding path. A focused
fixture confirmed that adoption registered the encoding without
creating a replacement pack.

Separating dedicated NVMe input reads from root output writes raised the
observed writer traffic to roughly 324 MiB/s per direction in the
unpaced arm. That arm still stopped on sustained global I/O pressure.
With a 48 MiB/s logical write cap, the control reached 22.37 GB in
495 s. It stopped on 25.14% global I/O full PSI and 3.43% local
I/O full PSI. The final interval recorded about 48 MiB/s in each
direction from the owned writer and higher read traffic from other
processes. These observations establish mixed storage contention
under otherwise ample memory. Both stops released the complete
scope and removed the partial standalone. No positional comparator
was produced. Resumable, independently verified assembly would
preserve work across such external pressure windows.

### Base-only isolation coverage

The first ordinary Q8 baseline passed its paired control. The following
base-only isolation requests native tensor types for the active groups.
Replaying the 326 effective overrides from its native log through the
pinned dry-run produced 912 rows and a predicted payload of 107,021.03 MiB.
The accepted Q8 and mixed witnesses lacked 314 of the requested
tensor-name/type pairs, all BF16. The missing forms included the input
and output embeddings and 240 shared or expert FFN tensors. The replay
establishes that the requested map falls outside the sealed class. It
does not establish payload equivalence for the remaining rows.

The existing strict admission behavior is correct for this map. A workload
that builds this control conventionally has to handle nearly the full
native payload despite using Q8 as its carrier. A further construction
qualification must preserve exact source identity, native layout,
the immutable Engram and the distinction between construction and
numerical evaluation evidence.
