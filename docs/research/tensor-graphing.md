# Tensor graph selected-load qualification

## Initial dense witness

A fresh selected process may score a candidate without serializing another
standalone GGUF. Its recipe names the exact authoritative primary and every
effective tensor payload. The initial selected-loader study qualified one dense
LFM3-1.7B BF16-to-Q8_0 override, `blk.0.ffn_down.weight`, without an imatrix.
A separate standalone artifact provides the numerical control.

The position-recording runtime scored two chunks at context 1,024, batch 512,
microbatch 256, four CPU threads, flash attention disabled, repacking disabled,
and requested offload 99. It reported 25 of 25 layers on physical PCI
`0000:18:00.0`. The two independent ordinary runs, two initial selected runs,
and one run through `SelectedTensorGraphBenchmark` produced identical traces
for all 1,022 positions. The trace SHA-256 was
`a6c4ab2eada4decd79c5ec14abd6006175cd09a1a12b9cab381e28c8652ab388`.
Trace mean KLD was 0.00008515984976086106 and candidate perplexity was 11.142591.
This qualifies the selected load for that recipe and execution route.

To reproduce, index the native GGUF, encode the one tensor with the qualified
native pack encoder, and register the exact effective recipe. Use the pinned
position-recording runtime with `--kl-divergence-base` against a reference
generated from the authoritative native LFM3 model using the stock general
corpus. Compare selected results to fresh standalone runs with the same
corpus, reference, and runtime settings. Require the same scored coordinates
and compare the complete positional traces before accepting the observation.

The runner verifies command settings, corpus and reference digests, binary
digest, the exact override set, actual GPU placement, actual offload depth,
positional coordinates and finite metrics. Graph observations are recorded
under a separate route-specific identity. The physical harness used a pinned
runtime and controlled environment. Qualification of runtime dependencies and
environment inheritance is still required before cross-host evidence reuse.

At this checkpoint the discovery scheduler used standalone benchmarking.
Later sections document opt-in production dispatch and ordinary fallback. LFM3 evidence does not qualify Qwen4 or
quantized tensors with different geometry, calibration or multi-tensor
dependencies.

## Layout and resource accounting before assembly

A resolved recipe can be measured without writing tensor payloads. The standalone
writer emits only its header and directory, computes alignment padding from the
chosen encodings, then removes the temporary directory artifact. On the same
287-tensor LFM3 candidate, the projected standalone size was 3,451,880,800 bytes,
exactly matching the retained export. Encoded tensor payloads accounted for
3,443,633,408 bytes. The other 8,247,392 bytes were serialization overhead.
The measurement used no GPU and no additional full GGUF.

Recipe resource accounting checks the exact type, shape, payload length and
digest before excluding any fixed component. The resulting optimization bytes
describe the projected serialized recipe. Runtime memory still requires a
separate placement measurement.

## Standalone export verification

With `source.prefer_verified_tensor_graph` enabled, production local finalists
now rebuild conventionally and undergo an independent ordinary benchmark
against the same identified corpus and native reference. This path bypasses
size-only export reuse and strips selected-loader controls inherited from the
environment. It first requires an exact artifact digest match and keeps the
fresh score and its logs beside the original benchmark, without overwriting
discovery evidence. A failed verification rejects the export.

When file bytes differ, a retained graph construction receipt can prove the
same content. It binds the measured file digest to every tensor name, shape,
type, byte count and payload digest, plus a canonical fingerprint of all GGUF
metadata. Header field order and physical tensor offsets can differ. Changes
to a metadata value or tensor payload fail verification. The independent
measurement keeps its actual rebuilt file digest. Ordinary reuse still uses
the original artifact identity rules.

Release reconciliation rebuilds the frontier from independently measured
finalists and rechecks decision-sensitive challengers. Every repetition
must be valid and identify the same standalone artifact before the more
conservative ordinary score can govern release selection. Selected score
dispatch uses the ordinary production scheduler when explicitly configured
with an exact paired qualification receipt. Unqualified candidates still use the ordinary
pipeline. A selected candidate that fails admission or measurement is rebuilt
and benchmarked conventionally.

## Restartable source inventory

Inventory schema 5 records the verified Linux file stamp with the published
tensor directory. A restart checks device, inode, size, mtime, ctime and the
directory digest before using the stored offsets and payload hashes. Legacy
indexes and platforms without a supported stamp take the complete scan path.
Back up the inventory with SQLite's backup operation before migration. To
roll back to an older binary, restore its schema-compatible inventory snapshot
or point it at a separate inventory. Keep the current database and packs.

The CLI indexed the official Qwen4 BF16 revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` in place. Its 912 tensors occupied
a 112,810,987,968-byte source with SHA-256
`6e5a3a7fe8900b49380ae36909ce78b926aa0a3b74d320f2504f591949b97d7e`.
The inventory reopened successfully and matched prior independent digests
for the 40,960,917,504-byte BF16 Engram table, the 65,536-byte BF16 PLE
convolution and all 30 revised MTP tensors. The full pass took 8:10 at
about 802 MiB peak process RSS and wrote no second model file.

On the LFM3 CLI check, a fresh inventory took 9.85 seconds and a fresh
process reopening the same receipt took 0.15 seconds with an identical
result. The full LFM3 scan was mostly cached by the OS. This compares
full verification with receipt-based restart, independent of cold disk
performance.

## Ordinary LFM3 discovery rehearsal

The bounded production CLI completed with the existing 4 MB LFM3 imatrix,
Q8_0 and Q4_K_M built-in baselines, and a normalized Bartowski comparison
baseline on physical GPU 1. Bartowski's pinned directory supplied all 287
assignments with an 8 MiB transfer. The configured comparison-only donor
remained in the measured cohort. Two defects had first admitted it into
coefficient fitting and then synthetic DuckDB anchor generation, even though
its role supplied no isolated measurements. The fixes exclude it at both
entry points and remove stale synthetic rows without editing measured truth.

The continuation reused the GPU plan, native reference, and compatible
isolation measurements. It completed prediction, hybrid scoring, and final
ordinary export with two local files and one provider reference. The CLI
generated the model card, isolation manifest and clone tensor maps. No scratch
lease files remained after exit. This run used conventional candidate scoring
with opt-in graph inventory and provider directory learning. It did not use a
selected qualification receipt.

For qualified selected runs, release reconciliation now independently scores
provisional survivors and measured near ties before applying the final
dominance and spacing rules. Decision-sensitive pairs repeat. The release
receipt retains both outcomes and uses the less favorable observed KLD for
ranking. This avoids selecting the most optimistic repeat. The provisional
archive remains intact.

## Pinned Qwen3.5 payload and paired inference

The Qwen3.5-0.8B case imported `blk.23.ffn_gate.weight` in Q4_K from the
Unsloth GGUF published at revision `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`.
A trusted prior payload digest verified the 2,064,384-byte extent. The
13,007,456-byte pack adds the metadata and directory required to load it.
The importer kept the original provider object identity and byte interval in
the pack receipt and registered the compact file in SQLite. Its effective
recipe used the local original BF16 source and retained all other tensors.

At context 1,024, two fresh selected loads and two independently loaded
standalone controls returned identical positional traces across 1,022 scored
positions. Native BF16 served as the reference. The runs used physical GPU 1
at 26 offloaded layers. Mean KLD was 0.0005460179856782876. The trace SHA-256
was `de8036d5e93db9715583fb83e8350a9d49abdd9e6dcff2ccb614ae9bbe214d0a`.
The temporary 1,552,385,088-byte standalone control was removed after
verification. The pack, reference, both route identities, all four scores
and the paired qualification receipt were kept. The comparison qualifies
this recipe in the recorded settings.

A multi-tensor selected admission can additionally bind the complete native
quantizer invocation to a verified recipe. That construction receipt includes
the authoritative source, quantizer and libraries, native policy, exact
override options, thread count, and applied imatrix digest. A fresh native
type plan must still agree with every tensor in the proposed recipe. Ordinary
graph-enabled candidates write the invocation and measured standalone digest
for later qualification.

An exact source-primary graph can carry protected tensor policies. Admission
checks every protected payload against the authoritative inventory. When
required, the successful runtime must confirm lazy placement for the configured
component. The footprint receipt binds the excluded bytes and projected
standalone size to the graph recipe and measured run. The standalone
verification still checks effective payloads and metadata before export.

## Lifecycle measurements

| Fixture | Ordinary runtime log span | Selected runtime log span | Construction avoided by selected scoring |
| --- | ---: | ---: | ---: |
| LFM3 one-tensor candidate, two repeats per route | 5.416–5.533 s | 5.445–5.726 s | 3,451,880,800-byte standalone write |
| Qwen3.5 one imported tensor, two repeats per route | 4.405–4.546 s | 4.470–5.292 s | 1,552,385,088-byte standalone write |

These are native process log spans for within-fixture paired comparisons.
The runs share a reference and compatible settings. They do not isolate
cold cache effects or include inventory and pack setup. Selected loading
did not demonstrate faster inference in these cases. Its measurable
opportunity is avoiding candidate assembly before scoring. Finalists still
need a standalone file.

Across the restartable LFM3 production rehearsal, 19 candidate stage
receipts contained completed General inference. Median process time was
4.45 seconds, preparation and quantization took 8.53 seconds, and scratch
admission waited 14.20 seconds. Those are separate medians across the
observed requests. They do not add to the median end-to-end request time.
The three native reference files occupied 20,690,445,764 bytes and remained
available for restart. The 11 startup observations were all reused on the
successful continuation. This operational record includes failed earlier
rehearsal stages and is separate from a matched full lifecycle comparison.

The clone CLI reproduced all 287 assignments in each of the three LFM3
manifest entries. Both local clones matched the original exports completely.
Their two redundant files reclaimed 3,628,989,504 bytes. The original
outputs and the distinct locally reconstructed provider artifact were
retained along with the verification and cleanup receipts.

Carrier identity is separate from source authority. A qualified carrier
requires the native construction proof, the carrier metadata digest, and
ordinary observations bound to an independently verified standalone artifact.
The production path compares protected tensor bytes and options to the
authoritative source even when the carrier is a different retained GGUF.

The Qwen4 compatibility fixture revealed one revised MTP router tensor
encoded as F32 with a trailing singleton dimension in the official BF16 GGUF.
The retained native Q8 carrier uses the squeezed shape. A separately verified
pack supplies the same 8,192 bytes in the carrier layout. Generic inventory
composition still requires equal layout. The qualified comparison allows
only an unchanged, byte-identical F32 tensor with one trailing singleton
removed, subject to the registered standalone proof.

## Reproducing the fresh selected runtime

`scripts/research/build-selected-runtime.sh` materializes the pinned
llama.cpp revision into an isolated build directory, applies the durable
imatrix patch and the fresh selected-loader and position-recorder patch, and
writes binary and patch SHA-256 manifests. Supply the relevant backend CMake
options. The script leaves the supplied checkout intact. Configure its source,
binary and conversion paths explicitly to qualify and use this runtime.

The fresh runtime recorder emits the evaluated block geometry, ordered token
coordinates, positional KLD values and probability differences. No
persistent context or mutation mode is required for selected loading. The
standard managed build remains available for conventional use.

A restart may reuse a selected candidate score after it has resolved the live
benchmark plan and revalidated the current qualification, recipe and durable
observation. Standalone comparisons keep a separate cache path and still
require their physical artifact identities. A selected score is never reused
as an ordinary finalist measurement.

Native tensor encoding uses a per-destination claim, so separate Linux
processes can share a completed encoding receipt without competing to write
the same pack. A pack found without an inventory receipt is reproduced in a
fresh staging file. Only a byte-identical candidate can be adopted. A
conflicting file remains available for diagnosis and is not overwritten.

## Reproduce the lifecycle aggregation

Pass the directory containing the `conventional` and `graph-overlap` runs to:

```bash
python3 scripts/research/summarize-tensor-graph-lifecycle.py /path/to/lfm3-lifecycle-comparison
```

The report uses retained stage receipts, benchmark metrics, final survivors,
wall-clock timings and the sampler's device counters. A running arm is marked
incomplete. Throughput uses retained General comparisons and full pipeline wall
time from successful runs. Scratch size is sampled, device I/O includes other
workstation activity, and peak RSS is a single-process maximum. Interpret the
sequential arms in light of cache state and the provider acquisition path.

Concurrent selected requests for the same inventory and recipe share a Linux
claim. Exact compatible observations can be rebound to another discovery
request from the inventory's `selected-evaluations` directory. The log must
still match its recorded digest, and deliberate qualification repeats do not
satisfy this reuse path. Reuse is reported separately from physical runs.

Before constructing a candidate from an indexed authoritative source on
Linux, MagicQuant checks the current file stamp and directory digest, then
binds protected tensor fingerprints from the verified inventory. The
protected tensor type, shape, length and offset must agree with the parsed
directory. This removes the repeated source-side payload read for BF16
Engram. Standalone output verification still checks the actual output payload.

### Matched LFM3 pipeline result

Both sequential arms ran the ordinary CLI on physical GPU 1, using the same
source, imatrix, reference token budgets, and discovery limits. The second
arm enabled pinned directories, the tensor inventory, and scratch overlap.
It did not use the selected evaluator. All 18 common discovery measurements
agreed in encoded size, General KLD, and perplexity. Final survivor keys,
metrics, and encoded sizes also agreed for all three finalists.

| Observed metric | Conventional | Graph-enabled |
| --- | ---: | ---: |
| Full pipeline wall time, seconds | 577.93 | 489.30 |
| Discovery comparisons per hour | 112.12 | 132.43 |
| Physical quantization requests logged | 21 | 22 |
| Additional standalone verification scores | 0 | 2 |
| Median per-candidate scratch queue wait, seconds | 14.023 | 1.909 |
| Median construction and preparation, seconds | 8.267 | 8.216 |
| Median benchmarking and persistence, seconds | 6.049 | 6.017 |
| Sampled peak scratch bytes | 3,261,816,927 | 3,261,827,798 |
| Sampled peak GPU bytes | 4,286,001,152 | 4,286,017,536 |
| Peak single-process RSS, KiB | 4,381,892 | 4,381,668 |

The second arm finished 88.63 seconds sooner, about 15.3% of the conventional
wall time. Shorter scratch waits were the largest observed stage difference.
The conventional arm ran first, so file cache and provider acquisition may
also account for part of the difference. This is one sequential comparison
with shared device I/O. It gives no isolated selected-scoring speed estimate
and shows no reduction in physical request count for these settings.

To inventory cache dependencies before an owner-approved cleanup, run
`python3 scripts/research/audit-tensor-inventory-retention.py INVENTORY`.
The read-only report shows which files are recorded for each source digest,
which recipes use the source as a primary or backing file, and which native
encoding contracts reference it as input or output. It flags referenced
sources with no size-matching file for recovery review. File size is a
triage check. Exact digest, ownership, active readers, and reconstruction
evidence still determine whether deletion is safe. Sources without current
recipe or encoding edges can be authoritative or irreplaceable and remain
retained by default.

The Qwen4 production and LFM3 selected-production inventory audits covered
five and four source identities respectively. Neither audit flagged a
referenced source with no size-matching location. These audits did not
rehash payloads or reclaim storage.

The revised Qwen4 file registered the same source and directory digests after
the one-time legacy reindex. A subsequent protected-payload verification
took 8.11 seconds, including metadata parsing and filesystem checks, and
read an 11,006,912-byte GGUF directory prefix without scanning the Engram
payload again. Both protected digests matched the independently retained
MQ-019B evidence. This measures the source proof path alone.

## Selected scoring through the production CLI

The LFM3 replay deliberately requested an existing hybrid with
`--ensure-qualified-tensor-config 0:4:0:1:1:1:1:1:0:0`. Its construction
receipt binds the native source, imatrix and quantizer invocation.
The selected recipe reused the Q8 anchor and a one-tensor, 223,270,208-byte
pack. Two paired ordinary and two paired selected runs agreed at all 15,345
positions under the current toolchain. The ordinary pipeline then performed
its own selected load on GPU 1 at 25 offloaded layers. Its trace matched
the paired controls byte-for-byte.

A fresh restart reused the selected observation and independently rebuilt
and evaluated the standalone. The rebuilt GGUF matched SHA-256
`ca202fad38731860b97c7ac006bbf1934f1e9e9ec660b389fb97f78f8ba643f5`.
Selected mean KLD was 0.003093585 and the ordinary evaluation reported
0.003094. Those values agree to the ordinary log's precision. The replay
selected two release finalists under its derived state. The specifically
requested hybrid was independently verified even though it was outside
that replay's release set. The experiment therefore covers production
selected scoring, restart reuse, and standalone equivalence. It does not
demonstrate promotion of a selected candidate into a release.

A qualification set can hold separate paired numerical receipts for one
effective recipe across runtime settings or offload depths. Those receipts
must agree on the construction proof. The benchmark selects a receipt
using the live reference, corpus, coordinates, executable, settings and
offload plan, then verifies observed placement against that receipt.
Reuse loads the exact recorded contract. Ambiguous placement expectations
for otherwise identical inputs cause ordinary fallback.

### Qwen4 revised carrier at a second offload depth

Two fresh ordinary and two fresh selected runs at 16/42 offloaded layers
on physical GPU 1 reproduced the 18-layer panel's exact 1,022-position
trace. The four new runs logged lazy BF16 Engram reads and the same ROCm
breakdown of 12,414 MiB of weights, 30 MiB of context and 321 MiB of
compute. Mean KLD was 0.020754113176978062. The existing 18-layer native
BF16 reference was held fixed, so this tests candidate placement for one
recipe and corpus. It does not establish equivalence between separately
generated BF16 references or other recipes and domains.

The panel reused the verified 79,801,831,744-byte standalone and a private
inventory backup. It wrote no full-model artifact. Total wall time was
4m46s. The ordinary native logs ended at 61s and 113s, and the selected
logs at 83s and 19s. This variation does not support a route speed
conclusion. Peak child RSS reported by time was 21,310,644 KiB.

The World 7 evidence directory is `qwen4-placement-panel.IAPLmn` within
the MQ-020 run root. It contains the exact launch arguments, harness,
preflight failures, inventory snapshot, trace files and qualification
receipt. The trace SHA-256 is
`a04737ca4e8f53745233ea0538bdb4aa53b72c5230920c27a77f93f1cd8719ef`.

Qualified graph planning uses an owned metadata scratch lease. It can
read the inventory and prepare a selected route while a different
candidate holds the same device's GGUF writer claim. A qualification
miss or unsuccessful selected evaluation acquires an ordinary writer
lease before constructing a GGUF. Both lease kinds use the same
live-owner and stale-cleanup rules.

The isolated LFM3 production replay `lfm3-metadata-lease-replay.CKace1`
tested fallback after moving the reference and corpus to a new workspace.
It exited 0, scored the rebuilt target with actual offload 25, and
completed release export and clone manifests. The target stage receipt
records a separate scratch fallback wait before ordinary construction.
The selected settings digest includes command argument paths, so the
earlier selected qualification is path-bound. This replay demonstrates
ordinary fallback after metadata planning. It does not add a new
selected-scoring measurement.

New paired studies may use the versioned content-addressed settings
digest. It keeps command order, option spellings, runtime parameters and
environment, and substitutes identity markers for the model, corpus and
reference paths. Those inputs are independently bound by the recipe,
corpus digest, reference digest and reference coordinates. Legacy
qualifications keep their original path-bound settings digest. A legacy
receipt cannot be reclassified by editing the settings hash.

A fresh LFM3 portable-settings control produced two ordinary and two
selected native runs on GPU 1 at 25 offloaded layers. All four traces
matched byte for byte at 15,345 positions. Trace SHA-256 is
`bc417bae1615547afc8c6e84326d715b164ea4819d6ef361e27f28f43a556c10`.
World 7 evidence is in `lfm3-portable-pair.BntIqw`, including the new
qualification and its independent inventory snapshot. The paired
controls used the same evaluation paths. Exercising the qualification
from a relocated production workflow is a separate verification.

The relocated ordinary CLI replay `lfm3-portable-replay.8Gn3ju` used
that portable qualification for a fresh selected observation
`585a6593-1d95-44bd-b133-6f7609658c08`. Its trace matched all four
paired controls. The target stage receipt records 0.099 seconds to
acquire metadata scratch, 28.074 seconds for preparation, and 4.223
seconds for selected scoring, with no GGUF writer fallback for this
target. These are observed stage times from a single replay.

Independent ordinary reconstruction of the requested target in the same
relocated run produced the original artifact SHA-256
`ca202fad38731860b97c7ac006bbf1934f1e9e9ec660b389fb97f78f8ba643f5`.
The ordinary scorer reported KLD 0.003094, consistent with the selected
mean to the printed precision. The separate standalone receipt binds the
verified graph recipe and the fresh ordinary evaluation. This target
was exercised on request alongside the ordinary survivor workflow.

Native encoding cache recovery checks registered aliases for an exact
payload match. Missing copies can be reacquired or regenerated. A corrupt
copy can be bypassed only when another registered location verifies
against the same encoding receipt. If the observed copies disagree and
none verifies, the cache refuses reuse and preserves the conflicting
files for investigation.

Selected donor resolution also checks alternate indexed locations. Each
accepted donor must match its recorded GGUF directory and the recipe's
exact tensor extent. The native execution receipt still names the chosen
path, and the post-load verification rechecks it. A bad directory or
payload cannot be substituted solely because its timestamp matches.

Virtual layout measurement now uses the verified primary GGUF structure
and indexed encoded tensor lengths. It does not open donor files or read
their payloads to project serialized bytes. Donor integrity is checked
separately before selected scoring and during standalone verification.
CPU-only checks against existing standalones matched 1,782,750,752 bytes
for LFM3 and 79,801,831,744 bytes for revised Qwen4. The measurements
took 6.12 and 7.82 seconds respectively, including the Python header
writer. Evidence is in `indexed-layout-verification.P1e4Qa`.

Standalone reconstruction uses the same exact-alternate rule for
overridden tensors when multiple indexed copies are available. Unchanged
tensors come directly from the recipe's primary. Final export still
verifies the complete effective tensor inventory. A CPU-only LFM3 test
registered a first-choice donor copy, corrupted its directory while
restoring the timestamp, and reconstructed the byte-identical standalone
from an alternate. The test removed its corrupt copy and verified
duplicate export, reclaiming 2,006,020,960 bytes. Evidence is in
`alias-export-proof.tMX7la`.

### Revised Qwen4 code-domain comparison

The second-domain panel generated a fresh authoritative BF16 reference
from the first two code-corpus chunks. The reference and all four
candidate runs used GPU 1 at 18/42 offloaded layers and reported lazy
BF16 Engram placement. The two fresh ordinary and two fresh selected
runs matched at all 1,022 evaluated positions. Mean KLD was
0.01902299907195283 and trace SHA-256 was
`1c588432d877b4a49886f48ff645e7190fc59252b184a6e86e25b990e4d92c06`.
The fresh BF16 reference SHA-256 was
`e59e7e6040023ade786a095d3be9854d31772b0b44d81f5b44c277d72875c532`.
The full panel took 6m55s and reused the verified mixed-map standalone.
This is a scoped code-corpus result for that recipe and pinned runtime.
Evidence is in `qwen4-code-pair.WpBYD7`.

Live selected evaluation and result reuse validate the corpus, reference
and toolchain with a change-aware file identity. On Linux the hash cache
includes device, inode and inode change time alongside size and
modification time. Without a reliable native stamp the graph route
rehashes the file. A same-size edit with restored modification time
therefore cannot reuse an earlier selected-input digest. Recorded
diagnostic reads still use retained evidence under their separate policy.

Graph construction and native pack encoding use those same change-aware
digests for the applied imatrix and quantizer toolchain. Existing
compatible receipts retain the same digest values. The regression changes
both an imatrix and an encoder in place while keeping their original
sizes and restoring their modification times.

The retention audit also accepts `--duplicate-root PATH` for an explicit
cleanup review. It hashes candidates and requires a verified whole-file
copy outside that root. It excludes symlinks from verified copies and
reports no directly reclaimable blocks for hard links. Reports are
time-of-check evidence. Keepers, ownership, active readers and external
references must be reconciled before deletion. The script does not
unlink files or change inventory rows.

For the qualified uncalibrated dense LFM3 path, discovery can regenerate
a missing encoded pack when the inventory already binds the exact native
encoding contract to a verified payload digest. It re-encodes only the
missing tensor and verifies that digest before publishing the new copy.
An unknown contract or a conflicting regeneration takes the ordinary
path. This does not enable fresh partial encoding for unqualified
architectures, tensor geometries or imatrix policies.

The CPU-only LFM3 regeneration test used a private inventory snapshot and
the current pinned quantizer. It encoded one tensor, removed the test
copy, and recovered it through the production graph resolver. The
recovered payload and effective recipe both matched the independent
historical identities. The historical quantizer contract itself could
not be replayed with the installed binaries and was kept distinct.
The test reclaimed 49,883,392 bytes from its two temporary packs.
Evidence is in `native-pack-regeneration.NcxQ1U`.

### Revised Qwen4 alternate expert map

A second effective recipe changed the three block-39 expert payloads
from Q6_K to Q8_0. The retained donor's historical label did not describe
its actual tensor types. The other 909 entries, including revised MTP,
BF16 Engram and protected PLE, matched the first recipe. The independent
79,996,866,880-byte standalone verified exactly. Two ordinary and two
selected runs at 18/42 offloaded layers matched all 1,022 positions
against the retained general BF16 reference. Mean KLD was
0.020575518747797436 and trace SHA-256 was
`e0877c65bbce49071312c9efa32b078876c7fdc6dbc1b202e10bca7cd40719a6`.

The alternate used 195,035,136 more serialized bytes and gave lower KLD
for this specific reference and corpus. The panel took 17m57s including
standalone construction, readback and scoring. World 7 evidence is in
`qwen4-alternate-map-plan.DXVGEe`. The reconstruction receipt identifies
the untouched source files, changed payloads, exact standalone digest and
paired traces. The temporary standalone was removed after verification,
reclaiming 79,996,866,880 bytes.

Selected preparation and standalone reconstruction retrieve candidate
donor locations for the whole changed tensor set in one inventory query.
The lookup preserves preferred-source ordering and checks the candidate
locations against the effective recipe's exact type, shape, length and
payload identity. Each chosen donor still goes through its existing
file and payload verification path.

On the alternate Qwen4 recipe, all 30 changed tensor locations matched
the earlier per-tensor query, including ordering. In six warm inventory
iterations the median lookup time was 1.891 ms for the per-tensor loop
and 0.354 ms for the batched query. This is metadata lookup time only,
excluding donor reads and end-to-end scoring. Evidence is in
`batched-donor-physical.2JNGyq`.

### First learning of a qualified stock anchor

The LFM3 Q8-0 first-learning trial removed the 287 Q8 rows and set aside
the prior Q8 score in a private copy. The ordinary production CLI
reused compatible calibration, native BF16 reference and hardware plan,
matched a native-construction proof to the selected Q8 recipe, and
scored it at 25 offloaded layers without a physical Q8 scratch build.
All 287 learned tensor names, types and group IDs matched the retained
ordinary map. The production trace matched both ordinary and both
selected paired controls at 15,345 positions. Its SHA-256 was
`ffb4dffd23974f9131ec0401492811b810151adcfab1da25d335eb50ca914de2`.

World 7 evidence is in `lfm3-q8-virtual-pair.whjBAs` and
`lfm3-q8-first-learning.i84G0u`. This demonstrates first learning in a
workspace with an existing exact paired qualification. Initial hardware
probing and models without a qualifying receipt can still require a
full anchor construction.

The first-learning replay exposed a release-ranking precision mismatch.
Its selected trace mean was 0.0030592457024001397 and llama.cpp printed
0.003059. The byte-identical ordinary Q8 alias had the printed score,
so it incorrectly appeared strictly better under the configured
epsilon and replaced the Q8 baseline label. Live selected scoring now
uses the same native printed scalar as ordinary scoring and verifies
its agreement with the retained trace. Earlier selected metrics that
used a different scalar are not live-equivalent. Compatible sealed logs
can supply the corrected scalar without another candidate inference.

The corrected Q8 replay reused the sealed selected log, recorded
KLD 0.003059, and retained the original `LM-Q8_0` survivor rather than
its byte-identical hybrid alias. Two fresh ordinary verification
receipts bind that graph recipe to standalone SHA-256
`3350a7a25220b33966af8df1d6ed0eebf6b0d2dd3866ef19876ae93e878b6e12`.
Export and clone-manifest generation completed. The two survivors were
the verified built-in Q8 baseline and the linked Bartowski comparator.
This physically exercises promotion of a selected stock baseline
through ordinary verification and export. It does not establish
promotion of a distinct selected hybrid.

Selected preflight hashes the runtime, corpus and reference and reads the
evaluation coordinates before acquiring a GPU scheduling slot. It
matches the configured single GPU and offload plan to the exact paired
route before reserving that slot. The benchmark or reuse path rechecks
the live inputs. When exact-source component exclusion and
verified lazy placement are enabled, dynamic offload uses the measured
native and anchor limits. Serialized GGUF size remains separate from
actual accelerator allocation.

When the hardware-plan cache misses, the ordinary pipeline now checks
whether a retained standalone anchor can serve as the probe input. It
requires the same native quantizer invocation, independently paired
construction proof, and an unchanged inventoried file and directory.
The matched file is still physically probed on the requested device.
Otherwise the pipeline constructs the ordinary probe GGUF.

A CPU-only resolver test admitted the retained LFM3 Q8 baseline with
SHA-256 `3350a7a25220b33966af8df1d6ed0eebf6b0d2dd3866ef19876ae93e878b6e12`
and declined a mismatched Q4 invocation. Evidence is retained in
`retained-probe-resolution.SQegd2`. This validates artifact selection,
not a fresh measurement of hardware probe performance.

A cold LFM3 hardware-plan probe reused the exact retained 1.72 GB Q8_0
standalone and the 3.23 GB native anchor. Both reached 25/25 layers on
physical GPU 1 with one benchmark slot. The isolated scratch contained
no newly constructed GGUF. The probe made no discovery requests.

### Repeated lifecycle with reversed order

The ordinary CLI replay at `82489f5d2a4e7c1b7905e679dbeec81e5f6cec20`
ran the graph-enabled arm first and the conventional arm second on physical
GPU 1. They completed in 445.54 and 491.48 seconds respectively. The three
reference receipts matched exactly. All 18 common General results matched in
KLD, perplexity and serialized bytes, and both arms kept the same three
survivors with identical scores and sizes. The graph-enabled arm logged
22 physical quantization requests and the conventional arm logged 21.
A one-second process sampler started during graph setup observed both an
owned encoder and an owned evaluator in 2 of 366 graph-enabled samples.
None of the 472 conventional samples showed that overlap. This counts
concurrent processes and does not measure GPU kernel occupancy.

The 45.94-second wall-time difference favors graph-enabled execution in
this pair. Reversing the order weakens the explanation that graph-enabled
execution benefited solely from always running second. Both pairs used
shared workstation resources and differed in multiple settings, including
pinned provider lookup and scratch overlap. Neither isolates the cost of
selected-range scoring or predicts production Qwen4 throughput.

The repeat recorded 131.85 conventional and 145.44 graph-enabled discovery
comparisons per hour. Median scratch queue wait was 13.374 and 1.830
seconds respectively. Median quantization with preparation was 8.071 and
8.159 seconds. Peak sampled scratch was approximately 3.26 GB in each
arm, and peak sampled accelerator allocation was approximately 4.29 GB
in each arm. Device writes during the sampled intervals were 28.76 GB
and 22.10 GB, including unrelated activity on the same device. Maximum
single-process RSS was approximately 4.38 million KiB in both arms.

The matched timing comparison used the existing pinned LFM3 runtime
for both arms. Its evaluator binary SHA-256 was
`3decfaf1784e2de70a1a188d170fe753f3e81f4460d041aa42b84e9eafce088e`.
The selected-layout paired qualification bound the separate managed
runtime, with evaluator SHA-256
`52ab25d1c80b85feeab6b4c449115190a0aabf7ecdf618a1564aac14e6d077dc`.
A finalist replay inherited the timing runtime and correctly used
ordinary scoring, even after the live native invocation reproduced the
exact standalone artifact. Neither an identical reference nor a
byte-identical candidate substitutes for evaluator identity.

### Distinct selected hybrid release

The ordinary CLI replay with the exact managed runtime admitted the paired
qualification for `0:4:0:1:1:1:1:1:0:0`. A selected observation supplied its
provisional printed KLD of 0.003094. Independent standalone evaluation
confirmed that KLD and 16.075294 perplexity. The hybrid remained in the
reconciled three-entry release and the clone configuration was exported.
The final GGUF was 1,782,750,752 bytes and matched the qualified standalone
digest `ca202fad38731860b97c7ac006bbf1934f1e9e9ec660b389fb97f78f8ba643f5`.
Production used GPU 1, the existing compatible imatrix and the retained
reference logits. The prior fallback observations remain separate.

On POSIX, during maintenance with writers to the included pack roots
stopped, add `--coalesce-generated-packs` to that duplicate-root audit to
consolidate exact immutable generated pack copies. This mode is opt-in.
It requires independently hashed generated packs on the same filesystem,
with matching owners, permissions, and modification timestamps so the
inventory's existing file checks remain valid. It atomically replaces
the duplicate with a hard link to the verified keeper and leaves both
registered paths available. Open readers can finish using the original
inode. Unique, imported, unmatched and already shared files remain
retained. Consolidated packs must continue to follow the normal
immutable publication contract.

In the World 7 maintenance fixture, the tool used two temporary copies of
the actual 24,941,696-byte native LFM3 pack and a private schema-5 snapshot.
Both registered paths remained usable, the preexisting reader retained the
same SHA-256, SQLite integrity passed, and both encoding rows were unchanged.
The operation released one file's 24,944,640 allocated bytes after the old
reader closed. It did not run against the production inventory.

### Bounded conditional restoration replay

The isolated LFM3 CLI replay enabled one restoration single and one
possible contextual rescue. It allowed two conditional requests and at
most 12 physical quantization requests. Selection dispatched the
incumbent rebuild and one restored hybrid through the same batch path
used for regular candidate evaluation. Both lacked paired receipts and
took ordinary construction and scoring. The rebuilt incumbent measured
1,099,628,064 bytes and 0.061757 KLD. The restored hybrid measured
1,064,812,064 bytes and 0.067593 KLD, survived independent ordinary
finalist verification, and was exported with its clone recipe. No
rescue candidate met the ordinary trigger, and no pair was attempted.
The run used seven total physical requests including finalization,
finished in 212.54 seconds, and left no GGUF in its scratch leases.
The run used retained calibration and reference evidence on GPU 1.

### Second built-in baseline control

A calibrated LFM3 Q4_K_M standalone rebuilt with the managed runtime
matched its recorded 1,099,628,064-byte native artifact digest
`aac15f62f512232cd22505c881e4bda5fc3f736e9cc0207485a3b0644bdf9c75`.
The Q8 carrier had different GGUF metadata, so the pairing harness
rejected it. A carrier laid out with the Q4 metadata used one alternate
`token_embd.weight` payload. An exact pack restored that tensor to the
stock Q4 recipe. Two ordinary and two selected fresh GPU 1 evaluations
at 25 offloaded layers matched all 15,345 evaluated positions. The common
trace SHA-256 was
`9ae949288c0e625e0706b5df9de50a39c30e1bcfe799f2f13fee92bfbca535d8`.
Ordinary printed KLD was 0.061757. This qualifies the exact calibrated
recipe and runtime, with initial construction used to establish the
control. It does not generalize partial encoding across Q4 policies.

This work exposed two length checks that read a symbolic link's own length.
The inventory and the prepared-source entry point now use the physical file
for extent checks and capacity planning. The configured source alias
remains in run provenance.

A production CLI restart removed the 287 learned Q4_K_M rows from its
private cohort. MagicQuant used the exact selected route and relearned all
287 tensor names, types, and group IDs, matching the ordinary map. The
live positional trace matched all four paired traces byte for byte. The
Q4 request used no scratch GGUF and issued no physical Q4 construction.
The prepared source was supplied through a symlink. The replay exposed a
separate size-estimation error in the older executable after that stage,
so it was canceled before accepting subsequent fallback benchmarks. The
cancellation preserved the Q4 observation and map and left no scratch
GGUF. The follow-up resolves the explicit source path before hardware
planning.

The restarted ordinary CLI with the conversion-entry fix resolved the
configured alias to the physical BF16 GGUF. A fresh hardware probe read
the 3.23 GiB native size and found 25 of 25 layers on physical GPU 1.
The native reference evaluation used that same size and layer count.
The earlier zero-size plans are historical and are superseded by this
physical probe.

### Ordinary scoring from an exact graph reconstruction

The production Q4_K_M replay used the managed runtime with lazy mode
explicitly disabled. The live evaluation settings could not reuse the
selected qualification. The construction attestation still matched, so
MagicQuant reconstructed an exact standalone rather than invoking the
native encoder for Q4. The scratch GGUF matched the full 1,099,628,064-byte
qualified artifact with digest
`aac15f62f512232cd22505c881e4bda5fc3f736e9cc0207485a3b0644bdf9c75`.
Ordinary scoring on physical GPU 1 at 25 layers recorded 0.061757 KLD
and 16.684766 perplexity. Benchmark evidence carried the standalone
digest and no selected observation. A separate deliberately incorrect
expected digest left neither a published nor a temporary GGUF. The
targeted replay stopped after the measurement and released its scratch.

A 24-layer LFM3 control exposed a capped-probe logging defect. The loader
completed perplexity on GPU 1, but the probe required a layer count and
had omitted verbose placement reporting. It rejected that usable route
and chose CPU. Capped probing and ordinary evaluation now request the
placement log before checking the count. The hardware-plan cache key
also distinguishes older capped plans. The physical rerun admitted GPU 1
and confirmed 24 of the model's 25 layers for both Q8_0 and the BF16
anchor. The configured cap remains enforced.

The 24-layer follow-through completed ordinary scoring of the exact
Q4_K_M reconstruction. The loader explicitly reported 24 of 25 layers
on GPU 1. This separate measured route reported 0.061826 KLD and
16.665337 perplexity. It retained the same standalone digest and did
not reuse the selected score from the 25-layer route. The bounded
exercise stopped after the result and released GPU and scratch.

Different native encoding contracts can produce identical generated pack
files. A second publication claim keyed by the whole-file SHA-256 allows
one verified durable pack to back both requests. Each request keeps its
own options, toolchain and calibration identity. If an alternate file
fails verification, MagicQuant retains the verified fresh output. A
physical LFM3 test ran four-thread and five-thread Q8_0 encoders
concurrently for the same dense tensor. Both contracts shared one pack,
and the tensor payload matched the independent ordinary Q8_0 reference.

## MQ-020B calibrated production discovery

The ordinary `pipeline` command can opt into calibrated LFM3 dense
encoding with `source.calibrated_dense_graph`. It resolves the actual
native type plan, including explicit overrides, before checking supported
BF16 row geometry, protected names, library identity and imatrix bytes.
The encoder batches missing contracts and publishes indexed packs. Its
coverage is defined by tested operator, geometry and format classes.
Scoring has a separate gate that currently requires an exact paired
construction and evaluation receipt. Byte-level encoder qualification
alone does not establish selected-load numerical compatibility.

Release selection uses independently measured ordinary standalones.
Near-ties receive additional observations, and ordinary construction is
available when graph preparation, placement or numerical validation
declines. The production path preserves ordinary execution when graphing
is disabled. Persistent Qwen4 score reuse remains disabled.

The match used separate inventories and campaign databases on physical
GPU 1, with identical General evaluation coordinates and imatrix. Arm A
forced ordinary fresh scores. Arm B started with the paired proof
inventory and no generated packs. Arm C inherited B's packs and forced
fresh scores. Arm D inherited B's compatible score evidence as well as
the packs. This is an ordered comparison on one workstation, with no
attempt to evict the shared OS page cache between arms.

The frozen conventional, cold graph and warm graph runs took 337.17,
425.39 and 389.24 seconds respectively. All three agreed on 18 unique
General comparisons, the eight-entry unspaced measured frontier and the
three curated survivors. Cold and warm graphing each measured three
candidates through the selected route. The cold run created 308 variants
in 2,926,287,872 bytes of packs. The warm run recorded 462 hits, including
variants used by multiple candidates, with zero new pack writes. The warm
run reduced preparation work and still took longer than the conventional
control end to end.

The first saved-score snapshot omitted the sealed selected-evaluation logs.
The ordinary evidence was still usable, but the contextual hybrid's selected
evidence failed verification. The discovery frontier then contained seven
entries and the release selection contained two. For an evidence-preserving
snapshot, copy the selected evaluation logs as well as the SQLite inventory
and the benchmark receipts. The incomplete snapshot remains a negative
control for that requirement.

The corrected snapshot completed in 174.31 seconds. It reused 17 candidate
evaluations and independently obtained five ordinary finalist observations.
The full measured frontier and curated survivor set again matched the
conventional control. This run measures score reuse plus final verification.
The comparison with the warm fresh arm separates that from reuse of tensor
encodings alone.

The revised Qwen4 physical control used the installed `c93e56b` source
identity, one retained ordinary GGUF and its corresponding selected graph.
Both processes matched the prior position trace exactly at 1,022 positions,
with mean positional KLD 0.020754113176978062 and 18 of 42 layers offloaded
on GPU 1. Both logged lazy BF16 Engram placement. The indexed Engram and
checked PLE convolution payloads matched the authoritative source. This
qualifies the tested fresh route under those settings. Readiness to resume
MQ-014 and persistent selected Qwen4 rankings remain outside this result.

Two independent ordinary/selected pairs for each LFM3 baseline used the
campaign imatrix, the intact BF16 primary, generated packs and physical
GPU 1 with 25 of 25 layers offloaded. The Q8_0 and Q4_K_M variants each
matched all tensor payloads and all 15,345 scored positions of their own
ordinary controls. A separate Q8_0 variant changed only
`blk.18.attn_q.weight` to Q6_K. The other 286 tensor payloads matched the
ordinary Q8_0 control. Two ordinary and two selected runs matched all
15,345 positions for that new construction. The Q6_K tensor occupied
3,440,640 bytes versus 4,456,448 in Q8_0. This verifies that the encoder
and fresh loader can construct and score an actual new map with the
campaign imatrix. Each qualification remains scoped to the recorded
payloads, reference coordinates, evaluator and placement.

In the follow-up ordinary discovery run, both production-imatrix baselines
encoded 154 missing tensors per baseline from the intact BF16 source.
The loader used each generated range for fresh scoring, and the pipeline
persisted both 287-row baseline maps. The two pack binding transactions
took 60 ms and 19 ms. The frozen cold run spent about 8.83 seconds across
308 separate binding transactions. The later implementation commits a
pack's validated bindings together and uses the exact indexed standalone
length where available. These measurements describe preparation stages
under different cache conditions.

## MQ-020C graph construction pilot

The first graph-first LFM3 pilot ran ordinary scoring with no selected
qualification file. It assembled 18 of 19 evaluation requests from graph
recipes. The remaining request used a native provider-normalized build.
There was one additional native hardware probe and two native export
builds. All 18 distinct General KLD and perplexity values matched the
MQ-020B conventional run at reported precision. The 17 graph-assembled
models were each 192 bytes smaller. Their initial exporter carried the
source metadata, so independent native export verification rejected the
artifact identity and the pilot ended before publication.

The native dry-run metadata control emitted all 50 fields of a separately
built Q8_0 control with identical values. The graph exporter now verifies
that sidecar and limits updates to native quantization and imatrix fields.
A changed sidecar and an architecture-context change both failed the
exporter check. This closes the identified metadata gap in the planned
header. Independent standalone reconstruction remains a separate gate.

The provider control independently reconstructed the original normalized
Bartowski invocation and reproduced its recorded artifact digest. The
pack encoder then matched all 154 changed payloads by exact type, shape,
size and digest, including the Q5_K embedding and 11 BF16-to-F32 attention
gate casts. Admission for these two operator/format cases now covers
compatible rank-two LFM3 tensors. Other source types, operators and row
geometries still follow their own admission rules.

On the patched ROCm runtime, Q8_0, Q4_K_M, a mixed BF16 isolation carrier,
and the normalized Bartowski baseline matched their independent native
controls in projected metadata, serialized length, and effective tensor
payloads. Each comparison used two ordinary and two selected GPU 1 runs
with 25 layers offloaded and 15,345 scored positions per run. The first
provider rehearsal used an incorrect attention-gate name comparison and
failed before scoring. The corrected gate accepted the previously verified
native provider artifact and reproduced its full positional trace.

The held-out contextual recipe `e0f046cb928e0f3c65fb2b0d3b30acef2c2a5cd5ff531f3df01b295aca9131d2`
was tested independently and excluded from the execution-class witness
manifest. Every one of its 287 exact tensor extents was covered by the
Q8_0, Q4_K_M, and BF16-context witnesses collectively. Its ordinary and
selected positional traces matched exactly. This validates one unseen
composition of witnessed payloads on the measured route. It leaves
unobserved extents, changed settings and other architectures outside the
qualified execution class.

### Ordinary production follow-up

See the [four-arm acceptance record](pipeline-performance-acceptance.md#mq-020c-matched-graph-first-discovery)
for adoption counts, lifecycle and cache effects. The follow-up ordinary
CLI rehearsal at `0050d12` sampled one witness and one novel composition.
Both matched independent ordinary scores at reported precision. Their
General KLD values were 0.061757 and 0.002267, respectively. The pipeline
reused verified native header geometry on 17 candidate preparations. It
kept all three independent finalist builds and wrote the two local
release artifacts using graph construction. The external survivor remained
linkable, and the independent finalist report survived export.

An initial whole-file checksum gate rejected both graph exports. Direct
inspection found identical typed metadata, lengths and all 287 named
tensor payloads in each matched export. Tensor directory order and
offsets differ. The archive retains each separate artifact digest, the
failed whole-file comparison and the structural evidence. Both
reconstruction identities remain distinguishable. The current-build
frontier, survivor set and all 18 distinct reported General comparisons
matched the conventional control.
