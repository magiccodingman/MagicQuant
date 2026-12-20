# Pipeline performance acceptance

> **Historical study.** The controls and settings here describe this experiment. For current behavior see [Tensor Graphing](../configuration.md#tensor-graphing) and [publication](../publication.md). Standalone finalist diagnostics are optional today.

MQ-020A studied the ordinary LFM3-1.7B pipeline on physical GPU 1 with dedicated NVMe scratch and one full-model writer on the device. All measured arms used the same prepared BF16 source, LFM3 imatrix, corpus definitions, candidate budget, and external recipe revision. The graph arms enabled an inventory, pinned external directory learning, and experimental scratch overlap. The paired warm arms restored the same completed snapshot before each run.

| Arm | Elapsed | Logged physical requests | Unique saved General comparisons |
| --- | ---: | ---: | ---: |
| Conventional | 571.43 s | 21 | 18 |
| Cold graph before persistence correction | 369.99 s | 22 | 18 |
| Corrected cold graph | 424.01 s | 22 | 18 |
| Warm graph, tracing off | 73.24 s | 2 | 18 |
| Warm graph, tracing on | 74.54 s | 2 | 18 |

All arms matched the General comparison data, three reference receipts and final survivor metrics. The initial cold run recorded one SQLite uniqueness failure while overlapping candidate preparations. Its zero exit status does not establish successful execution of every candidate. The corrected run completed 19 ordinary evaluation requests with 18 unique saved General comparisons and zero candidate failures. The ordinary scorer independently evaluated the local rebuilt finalists. A targeted regression verified concurrent benchmark placeholder creation under separate SQLite connections. The transaction ends before GPU admission.

The corrected cold graph run overlapped candidate quantizer and scorer subprocesses for 20.83 seconds. Directly observed median directory read time in the earlier cold graph run was 6.418 seconds for 15 misses and 1.600 milliseconds for 21 hits. Native subprocess work remained the largest directly instrumented interval category. The shorter aggregate graph lifecycle does not establish a reduction in physical requests. The paired warm replay measured one 1.30 second trace-on difference, with matched outputs and a fixed arm order.

The matched production run did not demonstrate partial encoding or fresh selected scoring. Existing exact qualification restrictions remain in force. Independent Qwen3.5 replay matched the prior standalone payload and exact 1,022-position trace digests across fresh ordinary and selected runs. Qwen4 controls retain their prior route-specific scope. Those evaluation receipts do not attest equivalence for additional native constructions. No broader recipe or persistent Qwen4 ranking is qualified.

See the [profiling instructions](../commands.md#pipeline-performance-tracing) for capture and interpretation. The MQ-020A review packet preserves each run configuration, exact base commit, toolchain identities, raw trace, numeric native log extract, resource sample, measured lifecycle comparison, and survivor manifests. The timeline represents elapsed intervals and does not infer dependency edges that were absent from the trace. Direct command and candidate work still needs finer attribution, including native transfer, synchronization, and reduction phases. GPU counters are device-wide, and sampled process I/O omits unsampled intervals.

Both Qwen4 production imatrix copies retained their reported SHA-256. The [Qwen4 cutover plan](qwen4-tensor-graph-cutover.md) remains separate from this acceptance record.

## MQ-020C matched graph-first discovery

The frozen matched implementation `28dc691` used the same native and
candidate inputs across the four ordinary LFM3 production runs on physical
GPU 1. The conventional arm generated fresh General, Code and Math reference
artifacts in a separate 169.59-second setup run. Their three checksums matched
the previous compatible references. Later arms shared the fresh references.

| Arm | Lifecycle | Native full build requests | Fresh selected discovery requests | Discovery requests reusing scores |
| --- | ---: | ---: | ---: | ---: |
| Conventional | 539.98 s | 25 | 0 | 0 |
| Cold graph, fresh scores | 558.34 s | 5 | 19 | 0 |
| Warm graph, fresh scores | 615.73 s | 5 | 19 | 0 |
| Warm graph, compatible scores | 306.89 s | 5 | 0 | 17 |

Each arm preserved 18 unique reported General comparisons, the measured
frontier and the three curated survivors. The 17 replay requests exclude
two anomaly evaluations that consumed already retained compatible
observations in selection. Every graph arm performed three native finalist
builds and retained five ordinary observations. The conventional arm
retained one observation per finalist. The distinct reported finalist
metrics and artifact sizes agreed. The repeats account for different
observation counts. Both full local exports still used native construction
in these four frozen arms. The subsequent export implementation routes
supported recipes through the verified graph and keeps the native finalist
controls independent.

The cold arm recorded 344 missing contracts and 1,332 hits. It published
3,306,284,288 serialized pack bytes. The warm fresh arm recorded 1,676
contract hits and no writes. The cold graph started scoring at 154.61
seconds versus 246.65 seconds for the conventional control. It did not
improve full lifecycle time. The warm fresh arm spent 46.32 seconds in
reference preparation versus 17.27 seconds cold, with larger sampled
physical reads under fixed run order. Repeated Python GGUF layout
parsing also contributed to preparation. The subsequent optimization
reuses verified header geometry using the exact sidecar and primary
directory digests and recalculates padded payload size for each recipe.
The matched four-way comparison describes the frozen implementation.
