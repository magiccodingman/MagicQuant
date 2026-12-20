# MQ-020D throughput and asynchronous execution

> **Historical study.** The controls and settings here describe this experiment. For current behavior see [Tensor Graphing](../configuration.md#tensor-graphing) and [publication](../publication.md). Standalone finalist diagnostics are optional today.

MQ-020D extends the [graph-first qualification](tensor-graphing.md) and
[matched LFM3 lifecycle record](pipeline-performance-acceptance.md). The
review starts at `dcc1636febc2a475702bd5bfb72683eadaffa263`. GPU 1
was the only accelerator assigned to the study. Both NVMe filesystems
were shared with other work and had independent physical backing.
The historical Qwen4 campaign remained paused.

## Production scheduling

Candidate scratch budgets are based on the authoritative GGUF size
and apply to each physical disk. Scratch artifacts hold their reservation
through evaluation and cleanup. Independently available filesystem blocks
are checked before admission. Temporary pack staging participates in
the same disk budget. The retained pack continues to consume real disk
space after staging ends. See [scratch admission and retention](scratch-overlap.md)
for the cross-process claim and cleanup boundaries.

Initial provider directory reads can overlap native reference validation.
Native reference generation depends on the authoritative input and
successful numerical route. Candidate scratch root count is not part of
that route. Verified encoding lookups use one SQLite query per requested
set. Disjoint missing contracts can proceed concurrently while duplicate
requests wait and recheck retained evidence. No graph execution claim
extends beyond its witnessed source, calibration, formats and runtime.
Selected discovery and native finalist verification remain separate.

The scheduler starts work from populated ready queues and records
readiness, dispatch, release and cancellation. Candidate workers remain
bounded by their preparation and evaluation capacity. Discovery still
waits for baseline learning before dependencies that use the learned
maps and for required isolation results before pruning. A cross-stage
candidate whose recipe depends on those results cannot be made ready by
increasing worker count.

## Verified comparisons

| LFM3 arm | Elapsed seconds | Native finalist builds | General comparisons |
| --- | ---: | ---: | ---: |
| Initial dual-scratch | 760.37 | 3 | 18 |
| Optimized dual-scratch | 564.29 | 3 | 18 |
| Warm dual-scratch with no early donor hint | 548.88 | 3 | 18 |
| Warm dual-scratch with a 128 MiB donor hint | 535.19 | 3 | 18 |

All four retained the same reported metrics, measured frontier and
survivors. The optimized arm reduced reference setup from 188.33 s to
41.28 s and first discovery score start from 367.35 s to 180.48 s.
All three existing reference definitions and checksums matched. The
native evaluator interval union under candidate evaluation remained near
98 s. The warm prefetch comparison changed that interval from 98.54 s to
98.39 s. A fixed-order comparison with shared caches cannot establish a
reliable throughput benefit of that size. Early donor prefetch stays off
by default.

The bounded CPU encoder panel produced identical hashes at 1, 4, 8 and 16
threads for the sampled tensor contracts. Two disjoint four-thread workers
took 7.95 s concurrently versus 15.71 s serially. Thread count remains in
construction identity and larger worker tests need their own evidence.

## Interpreting the traces

`scripts/research/summarize-throughput.py` produces mutually exclusive
observable wall categories and overlapping secondary work, queue depth,
rolling encoding demand and completed scores. Native scorer spans include
loading, transfers, inference and reductions. Device utilization and
NVMe pressure are independently sampled and can include other programs.
The trace records when work is observable, with an unattributed category
for gaps without enough evidence. Do not infer kernel-level causality or
identify a hard accelerator ceiling from sampled idle time.

The reviewed engineering branch stays separate from Qwen4 production
cutover. Persistent Qwen4 ranking requires a separate qualification.

## Storage placement and revised-source control

Cold production discovery took 556.81 s with the dedicated NVMe scratch and 581.38 s
with root scratch. Each configuration matched the same reference, 18
General comparisons, frontier and three survivors and retained three
native finalist builds. Both output and the durable inventory stayed on
the dedicated NVMe. This comparison moved temporary GGUF writes and left the source
and pack reads on their retained locations. The fixed order and sampled
host I/O pressure do not support a general preference for either NVMe.

The revised-source Qwen4 bounded check retained authoritative BF16 Engram,
the PLE convolution and the three PLE normalization payloads. The
separately mutable PLE key and value projections remained quantized.
With GPU 1 at 18 offloaded layers, both fresh routes reproduced all
1,022 recorded positions and the retained trace digest. This verified a
bounded donor hint on the retained construction. It leaves new Qwen4
construction classes, persistent ranking and production cutover open.

In a separate 24-map LFM3 selected cohort, one evaluator on GPU 1 took
98.40 s and two evaluators on the same GPU took 60.03 s. All 24 per-map
positional trace digests matched. Median measured ready wait fell from
11.94 s to 4.85 s. This supports a qualified two-evaluator experiment
for the tested dense cohort. The production slot policy remains
unchanged because the finite cohort does not cover other models,
context sizes or placements.

## MQ-020E evaluator saturation and preparation audit

The 24-map LFM3 controlled panel used the witnessed selected route, physical GPU 1,
the same ordered reference coordinates, and six preparation workers. Only the cap on
independently launched scorer processes changed. All four arms reproduced all 24
positional trace SHA-256 values. The table reports observed wall times in fixed arm
order on a shared host. The observation with four slots is a plateau witness,
without enough repeats to resolve a small difference between three and four.

| Evaluators | Wall seconds | Evaluations/hour | Mean scorer occupancy seconds |
| --- | ---: | ---: | ---: |
| 1 | 101.31 | 853 | 4.22 |
| 2 | 63.32 | 1,364 | 5.26 |
| 3 | 53.63 | 1,611 | 6.49 |
| 4 | 54.45 | 1,587 | 9.02 |

The 1 s sampler observed a peak of 9,799,892,992 dedicated VRAM bytes across the
panel and a peak at sampled PSS intervals of 4,775,532 KiB for the process tree.
Neither is a hard maximum. The selected evaluator logs report up to 1,745.34 MiB
each for GPU weights in this fixture and 268.77 MiB each for GPU compute buffers.
Each process has its own dedicated allocations. The opt-in production receipt
uses class identity, exact device identity and successful evaluation route,
an explicit footprint bound, and instantaneous headroom. The ordinary pipeline
panel is separate from the standalone observations above.

Reanalysis of the 564.29 s MQ-020D optimized trace places the first actual
selected evaluator child at 180.51 s. The child-process interval union is 97.87 s.
Under a priority-based disjoint classification of traced time after that start,
Python GGUF metadata reads account for 94.64 s, standalone graph export 65.90 s,
class-control wait 35.94 s, native quantization 27.57 s, encoding-contract wait
22.97 s, and other evaluator children 20.85 s. These are labeled interval
observations, not independent speedup estimates. The metadata operation's
inclusive union is 151.44 s, including overlap with other labels, and 11.08 s
had no named operation under this classification. The earlier coarse
scratch/publication attribution should not be treated as a measurement of
storage wait. Scratch admission itself occupies only milliseconds in this arm.
An observed 9.68 s metadata span contains 9.68 s inside its Python child. The
new opt-in profiler splits that child into import, directory parsing, protected
hashing, metadata verification, and result output.

The panel's inventory identifies 95.86–99.09% shared encoded bytes for the 276
recipe pairs, normalized to the larger payload in each pair. Encoded payload
overlap cannot establish unique device-resident allocation. The first changed
block is 0 for 144 pairs, 1 for 72, 10 for 36, 11 for 16, and 12 for 8.
Consequently, reusing the same whole-layer prefix for all maps would save no
complete LFM3 block. Late-diverging subfamilies are possible test cases.
Any reuse needs a validated boundary at each ordered microbatch, transfer
accounting, and compatible cache and recurrent state. A full serialized
llama context checkpoint does not establish an intermediate-layer operand
handoff. The ROCm backend allocates owned device buffers per model and frees
them with the owning buffer context. Using two contexts over one model
reuses the *same* weights and is inadequate evidence for divergent maps.
A divergent-map prototype would need shared read-only buffer ownership,
backend-address and layout compatibility checks, private changed weights,
and synchronized lifetime accounting.

The revised Qwen4 retained recipe has 117 rank-three expert tensor changes
from authoritative BF16 to Q8_0, three to Q6_K, and two rank-two PLE key/value
changes to Q8_0. The LFM3 calibrated encoder requires rank-two BF16 operands
and admits only a finite operator set. The selected graph class independently
requires the witnessed LFM3 architecture and construction policy. A retained
Qwen4 evaluation match can support loader behavior for that map and does not
qualify new component-aware calibrated construction. The protected payload
audit verifies the untouched 40,960,917,504-byte BF16 Engram table, PLE
convolution, and PLE normalization in that retained map.

### Ordinary CLI comparison and native reduction timings

The matched World7-only ordinary CLI comparison used the same build, the same
initial encoding inventory, and fresh scores. Serial finished in 626.85 s
and the three-slot-cap arm in 573.78 s, an 8.47% wall-time reduction in this
ordered pair. Both scored 19 exact positional traces under the same
evaluation contracts, reported the same numerical frontier and membership,
and produced the same three survivors and two identical local GGUFs.
Individual observation IDs and their bound evidence hashes remain independent.
The serial arm reached one evaluator child and a ready depth of two. The
concurrent arm reached three overlapping evaluator children and no queued
ready work. Excluding ordinary proof controls, selected child process union
was 92.81 s serial and 61.22 s concurrent. The interval from first selected
child startup to last child exit was 181.66 s serial and 156.83 s concurrent.
These host-process intervals include load and teardown.

A private timing build, linked against the same retained runtime libraries,
measured the original route and three CPU reduction worker counts for one
exact selected LFM3 map. All 12 runs reproduced the reference coordinates
and the positional trace. Median process wall times were 4.12 s for the
original, 4.09 s with 32 profiled reduction threads, 4.90 s with eight, and
6.20 s with four. At 32 threads, CPU reduction took 0.52 s, reference reads
0.52 s, decode submission 1.65 s, first explicit synchronization 0.045 s,
and logits access 0.17 s. Submission can run asynchronously and those timers
do not measure GPU-resident inference or PCIe wire traffic. Reducing the
thread count increased serial reduction cost without changing positional
scores. Effects on aggregate concurrent throughput were outside this
single-process test.

A separate fingerprinted GGUF read comparison reproduced the exact metadata
output in three trials per arm. The ordinary Python reader took a median
9.57 s, and the lab memoryview reader took 3.61 s. It retains the original
per-field digest boundaries and reuses the original parsing for all fields
outside four tokenizer arrays. The prototype uses private gguf-py hooks and
needs cross-version and malformed-input qualification before promotion.

### Sustained warm production panel and Brrr v1.2

The matched 32-map post-export production-scheduler batch took 156.14 s
with one slot and 80.42 s with three, or 737.81 and 1,432.46 fresh
evaluations per hour. Across the ordinary discovery and the lab batch,
all 51 positional traces and evaluation identities matched. The ordinary
numerical frontier, survivors and serialized exports were identical.
Both sustained batches observed 4,896 compatible encoding hits and no
misses. The first three complete 20 s windows independently met the
preregistered first-lookup readiness criteria. Every sampled look-up
window was 100% byte-ready with zero new encoding demand. The unfinished
last fractional window of the concurrent batch has no lookup sample.
These measurements apply to the verified warm encoding inventory.

The serial evaluator-process occupancy proxy was 99.43% and the concurrent
proxy was 99.33%. The concurrent scheduler held 232.55 slot-seconds over
79.89 seconds of elapsed reservation union. Slot-seconds are not elapsed
seconds. Neither measure establishes true native useful-inference duty cycle.
The warm preparation shadow observer paired 18 issued forecasts with real
ready events. Its median absolute error was 15 ms and p95 was 64 ms.
Eight late forecasts were excluded. One validated conditional single-slot
release was insufficient to establish runway accuracy for the cohort.
Reported preparation slack is scoped to single-slot, no-backlog observations.

### Same-map residency and revised Qwen4 partial operator evidence

Two LFM3 contexts over one read-only model reproduced every tested logit
byte of two independently loaded copies. At 25 requested offload layers,
GPU 1 reported 4,234,256,384 bytes after decode for separate copies and
2,391,445,504 bytes for one shared model. At eight requested layers, the
corresponding readings were 1,957,527,552 and 1,219,981,312 bytes. The same
placement and token histories were matched within each cohort. These are
device-wide snapshots for a sequential two-context probe. This establishes
same-map model sharing, with separate mutable context state. Sharing selected
tensor allocations across independently changed model owners still requires
an explicit immutable ownership, layout, synchronization and release contract.

CPU partial encoding of `blk.39.ffn_up_exps.weight` and
`blk.39.ffn_down_exps.weight` from revised Qwen4 reproduced the native
Q8_0 and Q6_K payloads exactly. Each used 256 populated experts from the
authoritative imatrix. These extend the earlier gate witness to up and down
operators on one block. The ordinary graph-construction contract still
requires supported rank-three slice encoding across remaining blocks,
source and imatrix identities, companion and placement checks, and paired
ordinary/selected scoring of newly produced maps. The existing qualified
selected class is LFM3-only. No Qwen4 production class or persistent ranking
was enabled by these witnesses.

The opt-in trace records batch request issuance before source and
candidate preparation. The Brrr summary reports issuance-to-evaluation
latency for candidates that link unambiguously to that batch. Older
traces, direct evaluations without a batch marker, and duplicate
candidate keys contribute no observation. This latency includes
preparation and queueing.

For calibrated batches, the trace records a verified-inventory snapshot
immediately before issuance. It records the primary source identity and
encoding contracts whose registered file stamps still match. The summary
joins that snapshot to the later resolved native plan. This yields a lower
bound for logical bytes ready at issuance. Unverified locations and
other construction routes are outside the metric, and an unavailable
snapshot produces no observation. First lookup readiness remains separate.
The snapshot span exposes its preparation cost.

### Prepared Qwen4 witness timings after removal of read pacing

Six fresh ordinary and six fresh selected measurements covered the same
three prepared Qwen4 witnesses. Each map reproduced its own exact trace
across four observations and 15,345 positions. The ordinary median
elapsed time to the final native timing record was 161.264 seconds
(range 137.947–245.203). Selected median was 179.872 seconds
(range 155.920–276.966). Dividing the completed scores by the sum of
those timestamps gives 20.00 ordinary and 17.73 selected scores per
hour for this small, separately measured panel. These are native
process timing estimates that exclude controller gaps and teardown.
They include loading and are specific to the observed witness mix,
storage state, execution route and order.

The successful bounded discovery had one fresh interior validation and
twenty reused candidate requests. The longer continuation combined
startup builds with two interior validations. Neither provides a
sustained mature window with verified continuous eligible slot-time.
Consequently this witness panel cannot serve as the denominator of
a mature Qwen4 BSR claim. A matched panel must record the same maps,
runtime and model state under prepared and ordinary issuance together
with eligibility, verified payload readiness and realized demand.
