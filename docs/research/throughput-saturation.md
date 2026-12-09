# MQ-020D throughput and asynchronous execution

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

Cold production discovery took 556.81 s with World 7 scratch and 581.38 s
with root scratch. Each configuration matched the same reference, 18
General comparisons, frontier and three survivors and retained three
native finalist builds. Both output and the durable inventory stayed on
World 7. This comparison moved temporary GGUF writes and left the source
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
