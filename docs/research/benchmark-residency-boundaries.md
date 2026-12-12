# Benchmark residency and streaming boundaries

In the pinned Qwen4 runtime, the model loader can queue initial device
uploads through four pinned host staging buffers and backend events.
The usual buffered file path uses 1 MiB per staging buffer. The
alignment-aware direct I/O path uses a separate size. Async upload
requires non-mmap loading, tensor validation disabled, and backend
support for async transfers, events, and host buffers. This code
implements startup uploads. It does not establish weight streaming
during inference.

For mmap the loader can assign a host-addressable backend buffer to
the mapped extent if supported. Lazy tensors bypass locking to avoid
faulting the whole extent. Sharing file-backed physical pages does
not demonstrate shared device allocations or shared execution state.

The standalone exact-map control occupied 79,736,820,032 serialized
bytes after writing. The authoritative BF16 Engram payload is
40,960,917,504 bytes and was lazy CPU-mapped in the selected witness.
The balance is 38,775,902,528 bytes and includes metadata and anything
the scored workload does not visit. It is neither active VRAM nor a
per-pass DMA forecast. As an illustrative transfer floor, moving 8 GiB
once at an assumed effective 16 GB/s takes 0.537 seconds on that link
before overlap. Repeating it each batch multiplies the service time by
the number of batches. Measure actual placement and bytes traversing
each link, storage misses, repacking, and startup/drain. For MoE,
count the actual expert slices visited independently in each map.

Cross-map device ownership needs a key including payload identity,
tensor shape and stride, backend and device identity, and packing
contract. A buffer can be recycled only after the last context
releases it and all backend events referencing it have completed.
Each context owns its mutable graph state and KV/recurrent storage.

A layer-major scheme must preserve each sequence's causal order and
private attention and recurrent state. Prefix state is reusable only
where all prior dependencies match, including embedded inputs, state
initialization, and numerical execution policy. An experiment must
account for checkpoint copies, retained state and restore time, and
verify exact positional output against an independent native run.

## Bounded transfer diagnostic

Compile `scripts/research/probe-hip-copy.cpp` with the qualified
runtime's `hipcc -O2 -std=c++17`. Run it under the normal exclusive
device lease with one device exposed and pass the independently
verified PCI address as the sole argument. The probe checks visibility
and PCI identity before allocating. It uses at most 64 MiB each of
device, pinned host, and pageable host buffers. It records nine
samples for each host allocation type, direction, and size from
4 KiB through 64 MiB. Submission and synchronized completion are
host monotonic-clock measurements. These isolated copies do not
measure overlap with model kernels or storage-to-device throughput.

On the R9700 GPU 1 witness, nine 64 MiB samples per combination yielded
the following synchronized completion bandwidths and submission times.

| Direction | Host allocation | Median effective GB/s | Median host submission |
| --- | --- | ---: | ---: |
| H2D | Pageable | 14.34 | 4,672 µs |
| H2D | Pinned | 14.44 | 2.38 µs |
| D2H | Pageable | 13.93 | 4,811 µs |
| D2H | Pinned | 14.00 | 3.56 µs |

For this large buffer the pinned path released the host submitter
quickly, while synchronized completion bandwidth was similar. It is
therefore a candidate for a staged design with measured overlap. An
extra 8 GiB H2D pass at the measured pinned completion rate would take
about 0.595 seconds for transfer service alone if that rate held.
The actual workload must establish its transfer count, bytes, staging
and storage contention, and overlap independently.

## Matched full and partial LFM3 ROCm capture

The standalone LFM3 Q8_0 control and traced run used the same pinned
runtime, GPU 1, two 2,048-token reference chunks, batch 512, ubatch
256, four CPU threads, and disabled graph reuse. The untraced and
traced files matched exactly within each placement across all 2,046
scored positions. The traces at 25/25 and 8/25 layers used different
numerical routes and have distinct positional hashes.

| Actual GPU layers | Kernel events | Kernel interval union, s | Device copies | Copy interval union, s | Kernel and copy overlap, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25/25 | 12,802 | 0.328 | 264 | 0.210 | 0.000000 |
| 8/25 | 13,368 | 0.265 | 2,836 | 1.432 | 0.000068 |

The largest difference was H2D copy service, 0.136 s from 255 events
at full offload and 1.307 s from 2,315 events with partial offload.
Copy CSVs lack byte counts. The intervals cover the entire captured
process and cannot be used as native BDC. A native decode-call timer
includes host dispatch and synchronization as well as computation.
The readback uses an independent exact positional control for each
placement, with no inference-equivalence assertion between placements.

| Actual GPU layers | Untraced invocation, s | Traced invocation, s | Untraced decode calls, s | Traced decode calls, s |
| --- | ---: | ---: | ---: | ---: |
| 25/25 | 9.46 | 9.51 | 6.825 | 7.312 |
| 8/25 | 7.75 | 8.83 | 6.021 | 6.643 |

Single ordered pairs are insufficient to estimate profiler perturbation
or select a throughput winner. For example, reference read time
changed from 0.841 s to 0.052 s in the 25-layer pair. That change
is larger than the end-to-end wall difference. A previous attempt
requested context 1,024 against this 2,048-token reference and
failed to score despite the native process returning success. Use
both a successful exit and the actual positional result.

Reproduction uses `rocprofv3 --runtime-trace --output-format csv`
on the traced arm and `MQ_EVAL_POSITION_RECORD` in both. Preserve
the runtime and reference identities, actual layer receipts, original
CSV and timers, and exact byte comparisons. No additional copy of the
candidate model is needed to retain these measurements.

### Host-budgeted donor advice

For an evaluator with a qualified host-memory reservation, donor
prefetch advice runs after GPU admission and rechecks host headroom.
It caps speculative advice at the configured prefetch limit and the
currently available bytes beyond that evaluator's reservation. If no
headroom can be observed, it skips the advice. Queued requests on
this path no longer issue eager donor I/O while waiting for GPU
admission. The existing unbudgeted route retains its earlier advice
point. This policy concerns advisory file readahead; it does not
establish resident or pinned bytes and does not evict process-external
cache. Its physical throughput impact remains to be measured.

### Same-device evaluator concurrency control

The bounded LFM3 Q8_0 panel ran two independent native processes for
the same candidate and reference. Each request scored 2,046 positions.
The panel alternated serial-first and concurrent-first, two pairs
per placement. It used the retained imatrix-derived artifact, corpus
and reference, GPU 1, a 2,048-token context, batch 512, ubatch 256,
four CPU threads per evaluator and disabled graph reuse. It wrote no
new GGUF. All observed records matched the independently retained
untraced positional record within each placement.

| GPU placement | Evaluators at once | Mean wall time for two requests, s | Peak sampled device bytes |
| --- | ---: | ---: | ---: |
| 8/25 | 1 | 15.43 | 1,482,629,120 |
| 8/25 | 2 | 8.52 | 2,905,268,224 |
| 25/25 | 1 | 16.53 | 2,533,294,080 |
| 25/25 | 2 | 8.62 | 5,006,622,720 |

The observed aggregate throughput multipliers were 1.81 and 1.92
at partial and full offload respectively. Peak device allocations
almost doubled. This establishes a benefit for a warm, same-map,
short LFM3 workload with ample resource headroom. It does not
establish fit or benefit for distinct maps, near-capacity Qwen4,
or production queue behavior. The run guard bounded per-process
wall time, sampled device use and system available RAM, and kept
the existing exclusive workstation leases. An initial harness
attempt failed when the native log included non-UTF-8 bytes. Its
positional output still matched the control. The completed panel
checks the binary log for its ASCII placement markers.

### Distinct-map independent allocation control

The same alternating serial/concurrent panel was repeated with the
retained LFM3 native Q8_0 and discovered hybrid MQ-Q4_K_M_1 outputs.
The names reflect their recipe families. The exact files differ in
one of 287 tensor assignments. A pinned GGUF reader and whole-payload
hash comparison found 286 same-name, same-layout and byte-identical
tensors totaling 1,559,463,168 bytes, out of 3,612,494,336 encoded
bytes across both maps. This is a serialized payload overlap measure.
Any device-sharing plan must additionally check actual placement and
derived backend layout.

| GPU placement | Evaluators at once | Mean wall time for two requests, s | Peak sampled device bytes |
| --- | ---: | ---: | ---: |
| 8/25 | 1 | 17.03 | 1,482,629,120 |
| 8/25 | 2 | 9.42 | 2,844,053,504 |
| 25/25 | 1 | 16.63 | 2,533,306,368 |
| 25/25 | 2 | 8.92 | 4,944,572,416 |

All 16 successful invocations matched their corresponding
map and placement controls byte-for-byte across 2,046 positions.
The two maps produced distinct hashes within each placement.
Independent concurrent execution improved aggregate throughput by
1.81 and 1.86 respectively. Device allocation remained close to
the sum of independent model and context allocations, despite the
large serialized overlap. These results establish the independent
allocation comparison for a future cross-map sharing prototype.
They do not establish transfer or allocation savings for that prototype
or predict near-capacity performance.

### Distinct-map shared device buffer witness

The GPU 1 micrograph uses real payload extents from the two retained
LFM3 maps. Both graphs use the identical 16,711,680-byte Q8_0
`blk.1.ffn_down.weight`. Their second operations use their respective
`token_embd.weight` payloads, Q8_0 and Q6_K. These are two independent
matrix multiplications per graph, with deterministic FP32 inputs of
16 columns. The embedding payload is used as a matrix operand here.
This is a backend isolation test rather than a model inference trace.

The independent controls allocated each weight separately. The shared
case reused one backend weight buffer from two independently
initialized GPU backend contexts and kept both activations and changed
weights private. The sum of explicit weight buffer sizes fell from
526,991,360 to 510,279,680 bytes. One transfer of 16,711,680 bytes was
eliminated by construction. The two graph arenas allocated another
17,891,328 bytes total. These figures describe the explicit buffers
and uploads, excluding backend allocator pools and driver overhead.

Both shared graphs matched their respective independent output bytes
in sequential and concurrent execution. The distinct maps returned
different output bytes. The surviving graph also matched after the
other graph arena and private weight were freed. The original shared
arena was retained by an outer owner until both graphs finished.
This does not implement an eviction policy, llama.cpp model-level
weight sharing, or automatic graph lifetime accounting.

Reproduce with `scripts/research/probe-ggml-shared-weights.cpp` linked
against the pinned GPU backend build. Run under the exclusive GPU
lease with one GPU visible, then pass its expected PCI address and
three weight slices. Each slice supplies a verified GGUF path, payload
offset, length, ggml type name, width and height. Preserve the slice
digests and actual device log alongside the JSON result.

### Bounded tensor streaming witness

Eight actual LFM3 Q8_0 feed-forward weight tensors were used as
independent matrix operands on GPU 1 with 128 input columns. A resident
control uploaded all eight. The alternative read their exact GGUF
file extents into two pinned host buffers and issued asynchronous
tensor sets followed by GPU graph execution on two backend queues.
It synchronized each slot before reusing its staging or collecting
output. There were three measured passes. All 24 streamed outputs
matched the resident GPU outputs byte for byte.

| Route | Explicit device weight bytes | Three-pass scoring wall, s |
| --- | ---: | ---: |
| Resident GPU | 133,693,440 | 0.0120 |
| Streamed GPU | 33,423,360 | 0.0726 |
| CPU-only matrix control, four threads | 0 | 0.1753 |

Device weight capacity fell fourfold, at the cost of 33,423,360 pinned
host bytes and 133,693,440 logical bytes read and uploaded each pass.
The CPU control uses a different numerical execution route. Its
maximum absolute output delta from the GPU result was 0.001338.
These are standalone matrix workloads with local steady-state file
reads. They do not measure full causal inference or cold storage
behavior.

The matching profiled streaming arm took 0.0781 s. Timestamp filtering
to the recorded monotonic scoring interval found 24 H2D copies with
0.02813 s interval union, 48 kernels with 0.00244 s interval union,
and 24 D2H copies with 0.00205 s interval union. Observed H2D and
kernel overlap was zero. Two staging slots and an asynchronous API
therefore did not produce measured overlap in this witness. The
copy trace does not carry bytes. The payload and call accounting
provide the logical upload size.

Use `scripts/research/probe-ggml-streaming.cpp` linked against the
pinned ggml GPU and CPU backends. It accepts the PCI address and at
least four verified same-layout weight slices in the format described
above. Keep the phase timestamps, slice receipts and profiler CSVs.
Operate out-of-core policy development behind the exact full-model
reference gate.

### Exact prefix-state restore and its cost

The pinned llama.cpp LFM3 case used the same retained Q8_0 model
at 25/25 GPU layers in two independently initialized contexts. It
decoded a deterministic 128-token prefix and two distinct 16-token
suffixes. The independent controls recomputed the prefix per suffix.
The alternate route saved sequence 0 once, then restored it into
a cleared second context before each suffix. Each suffix's full
logits, 16 rows of 128,000 FP32 values, matched its independent
control byte for byte. The runtime logged both KV and recurrent
buffers for each context. The state snapshot occupied 3,526,284 bytes.

A cold ordered run initially showed a large apparent saving because
the first control included model-kernel startup. A second probe
warmed both contexts and the restore route before measuring. Its
independent controls took 0.0540 s total. Single-prefix computation
took 0.0148 s, serialization 0.1117 s, two restores 0.0447 s, and
the two suffixes 0.0211 s. The 0.1923 s combined path was slower.
Even before serialization amortization, the observed average restore
cost exceeded this short prefix's compute time. Keep recomputation
for this tested regime. Longer prefixes and device-local checkpoint
representations were not measured.

Cross-map use is invalid for the two retained LFM3 maps in the
preceding allocation control. The only changed tensor is the token
embedding, and the pinned LFM3 graph consumes it before the first
layer. Their numerical prefix can diverge immediately. This is a
benchmark-specific reuse boundary independent of the ability to share
immutable tensor allocations. The research probe lives in
`scripts/research/probe-llama-prefix-state.cpp`.

### Native scoring-window attribution

A private rebuild of the pinned perplexity implementation added
opt-in monotonic phase timestamps, without changing its calls,
configuration or score reduction. The instrumented runs at 25/25
and 8/25 GPU layers matched their exact uninstrumented positional
controls. The new marker interval separates the scoring loop from
initial loading, warmup and teardown.

| Observed scoring work | 25/25 GPU layers | 8/25 GPU layers |
| --- | ---: | ---: |
| Scoring window, s | 7.591 | 7.254 |
| Client decode, logits access and sync union, s | 7.465 | 7.126 |
| Device kernel interval union, s | 0.321 | 0.262 |
| Device H2D copy interval union, s | 0.0068 | 1.256 |
| Device D2H copy interval union, s | 0.0746 | 0.1250 |
| Reference reads, s | 0.0570 | 0.0566 |
| CPU KLD reduction, s | 0.0671 | 0.0683 |

Scoring-window H2D events rose from 80 to 2,256 with partial offload.
The decode, logits and synchronization calls occupied about 98%
of the window in both arms. GPU kernel intervals occupied about 4.2%
and 3.6% respectively. These denominators isolate the scoring window.
The client interval can include CPU compute, runtime dispatch or
waiting, and cannot assign all unaccounted time to CPU arithmetic or
establish native BDC for the complete pipeline. The comparable wall
times here are single paired captures.

Apply `scripts/research/llama-perplexity-phase-markers.patch` to the
already instrumented positional scorer source used in MQ-021.
Rebuild the perplexity implementation separately to avoid changing the
qualified runtime in place. Set `MQ_EVAL_PHASE_TRACE` to a private
CSV path, retain the matching ROCm CSVs, and run
`scripts/research/summarize-native-scoring-phases.py PHASES PROFILE_DIR`.

### HIP API attribution in the LFM3 phase-profile windows

Reanalysis clips ROCm HIP API, kernel and copy intervals to the same
native monotonic scoring window, then measures their unions. The API
intervals can include host blocking. Concurrent API and device intervals
are counted once in the combined coverage.

| Offload depth | Scoring (s) | HIP API union (s) | Device kernel and copy union (s) | API/device overlap (s) | Outside those intervals (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 | 7.591 | 0.891 | 0.402 | 0.239 | 6.538 |
| 8 | 7.254 | 2.550 | 1.643 | 1.586 | 4.647 |

At depth 25 the 64 stream synchronization calls covered 0.099 s.
The trace also recorded 353 host allocations (0.050 s), 353 frees
(0.233 s), and a module load (0.205 s). Those costs identify possible
startup and allocator effects in these short scores. They cannot explain
the unobserved 6.538 s. This accounting does not attribute time outside
the recorded intervals to the GPU, working CPU threads, synchronization,
or scheduler waits. A controlled trace-coverage witness and native
scheduler/CPU spans are needed before treating the discrepancy as an
optimization opportunity.

### Independent ROCm capture control

A private HIP probe on physical PCI device `0000:18:00.0` ran 128
same-stream arithmetic kernels between HIP events. A pinned 1 MiB
round trip supplied copy events and returned values checked against
the expected integer recurrence. In three traced runs all 128
dispatch IDs were unique and their intervals fell within the
host-monotonic launch and synchronization window. The activity union
covered 16.373–16.867 ms in HIP event windows of 17.833–18.204 ms.
Recorded overlaps of up to 0.012 ms were unioned. The median traced
to untraced HIP event ratio was 1.03, with individual ratios between
0.97 and 1.35. These three ordered pairs establish basic dispatch
coverage and clock alignment for the control. Mixed backend inference
and profiler overhead in production need their own measurements.

### Per-thread Linux scheduler counters

An unprofiled, phase-marked LFM3 repeat sampled per-thread
`/proc/<pid>/task/<tid>/schedstat` approximately every 101 ms.
Both runs reproduced their earlier positional records exactly.
At depth 25, 11.988 s of the 12.055 s scoring span contained
7.790 scheduled CPU core-seconds and 0.138 runnable-wait
core-seconds. At depth 8, 6.551 s of the 6.714 s span contained
14.372 scheduled core-seconds and 0.104 runnable-wait core-seconds.
The counters measure scheduled execution, including busy waiting,
and sum across threads. They do not partition the wall clock into
GPU and CPU work. The runs were sequential and their scoring times
differ from the prior GPU-traced arms. They do establish substantial
host activity and little observed runnable wait in these samples.

A simultaneous trace and scheduler-sampling repeat also reproduced
both positional records. Depth 25 scored in 8.503 s with 0.398 s of
observed device activity and 1.397 s of HIP API activity. The same
window contained 16.915 scheduled CPU core-seconds and 0.082
runnable-wait core-seconds. Depth 8 scored in 7.245 s with 1.642 s
of device activity, 2.486 s of HIP API activity, 22.116 scheduled
CPU core-seconds and 0.122 runnable-wait core-seconds. A union of
the observed API and device intervals left 6.948 s and 4.702 s
unattributed, respectively. Worker scheduling data does not identify
the executing functions or separate useful work from spin loops.
The profiled and unprofiled repeats have different host scheduling
activity, so these results do not isolate tracing overhead.

### Native scheduler boundaries

A private ggml build recorded split preparation and backend dispatch
on the same monotonic clock as the native scoring spans. Both LFM3
offload depths reproduced their earlier positional records exactly.
The depth-25 score took 8.246 s. GPU-backend dispatch calls accounted
for 7.101 s of that window, with 0.402 s of observed device activity.
The union of scheduler and device intervals covered 7.210 s. CPU
split dispatch accounted for only 0.002 s. At depth 8, the score
took 7.735 s. GPU-backend split preparation and dispatch accounted
for 1.815 s and 3.603 s respectively, and CPU dispatch for 1.397 s.
The union of scheduler and device intervals covered 6.974 s.

The discrepancy is concentrated inside GPU-backend calls at full
offload. Those calls include host-side fusion planning, graph
management, runtime submissions, and any internal waits. They still
do not measure GPU kernel duty cycle. The next useful discrimination
is fusion selection and graph evaluation inside the backend, with
matched positional controls. Global CPU scheduling pressure did not
explain the disparity in the traced runs.

### Native expert-cache route

The pinned native runtime exposes `--cpu-moe`, `--n-cpu-moe`,
`--moe-cache-mib`, and `--moe-cache-cpu-share`. For a GPU-assigned
layer with all relevant experts in host memory, the cache allocates
device banks by expert layout and scales. On a qualifying microbatch,
the scheduler reads the actual routing IDs and uploads only cache
misses. It can reuse existing device slots or, when supported, send
some misses to host computation. The ordinary host-weight copy path
can also copy only selected experts for qualifying `MUL_MAT_ID`
splits, with an explicit synchronization to collect the IDs.

Small-batch cache lookups only apply at up to 32 tokens and only if
the group's slots can cover the selected experts. Larger batches
use the ordinary graph, which can still copy existing cached experts.
An unpartitioned 512 MiB bank has room for at most 159 complete
Q8_0 three-matrix Qwen4 expert slots after just the reserved slot.
Actual capacity can be lower after layout groups, alignment, scales
and CPU-miss slots. The current 256-token Qwen4 microbatch cannot
qualify the small-batch route. A cache test needs matched smaller
microbatches in both arms, a fixed placement, and the native cache
upload and hit evidence before drawing performance conclusions.
The pinned dense `--n-cpu-ffn` option changes weight placement.
It alone does not establish GPU streaming or layer-level overlap.

### Native fusion dispatch attribution

A scoped GPU 1 run interposed the pinned exported `ggml_cuda_try_fuse`
function and correlated its host monotonic intervals with scheduler
dispatch, decode spans and ROCm runtime traces. The complete two-chunk
LFM3 positional records were byte-identical to their uninstrumented
controls at both offload depths.

| GPU layers | Decode wall s | GPU dispatch in decode s | Fusion call union in dispatch s | Dispatch time inside fusion |
| --- | ---: | ---: | ---: | ---: |
| 25/25 | 7.232 | 7.132 | 0.0506 | 0.71% |
| 8/25 | 6.564 | 3.199 | 0.0185 | 0.58% |

The interposer captured 7,728 and 4,683 calls, below its 100,000-row
limit. This makes the measured fusion entry point a low-priority
optimization target. The result does not explain the remaining host
dispatch interval or rule out other graph handling outside this symbol.
The interposed full-depth scoring window was 8.319 s versus 8.246 s
in the earlier scheduler-only capture. The single fixed-order
comparison cannot isolate instrumentation overhead from run variation.

The process leader's Linux scheduler counters bound CPU execution
during the same GPU dispatch spans. For each adjacent read, subtract
the maximum time outside dispatch from the elapsed on-CPU counter
delta. Use the outer sample timestamps to account for read skew.
This gives at least 7.045 s of 7.132 s at depth 25 (98.8%) and
3.105 s of 3.199 s at depth 8 (97.1%) on-CPU in the process leader.
Most of the measured dispatch interval therefore cannot be explained
by that thread being descheduled. These bounds cannot separate useful
host computation, CPU-side driver work, and active polling.

Removing `--verbose` reduced native log sizes from 133 to 6.6 kB
at full offload and from 135 to 6.7 kB at partial offload. Both
positional outputs remained byte-identical. Scoring windows were
8.077 and 7.661 s. The GPU dispatch intervals still occupied 7.275
and 3.448 s of decode, with main-thread on-CPU lower bounds of 99.1%
and 96.3%. The fixed-order observations rule out verbose logging as
the dominant explanation for the dispatch interval. They do not
resolve a small logging cost. Hardware performance counters were
unavailable under the current workstation policy.

### Host instruction sampling on the native route

A process-local main-thread CPU timer sampled the instruction pointer
inside the same decode and GPU dispatch intervals. It required no
workstation profiling policy change. Both positional traces matched
the pinned numerical controls at depths 25 and 8. The largest direct
sample category was ROCm 7.2.4 hipBLASLt. Its hottest identified symbol
at both depths was TensileLite `findAllSolutionsGroupedGemm`, with
1,796 samples at full offload and 554 at partial offload. The library
also spent samples in hardware predicates and distance matching.
This localizes a substantial part of the gap to host-side BLAS
solution selection. Per-library samples outside hipBLASLt cannot be
assigned to that call without stack evidence. The sampler changed the
full-depth scoring window from 8.077 s in the quiet control to 8.919 s
in this single fixed-order run. These are sampled attribution results,
with timing perturbation, and not an optimization benchmark.

### Process-scoped rocBLAS route control

On the pinned ROCm 7.2.4 build, setting `ROCBLAS_USE_HIPBLASLT=0`
only for the guarded scorer changed the observed LFM3 scoring window
from 8.077 to 1.446 s at 25/25 GPU layers and from 7.661 to 4.526 s
at 8/25. Decode GPU dispatch fell from 7.275 to 0.251 s and from
3.448 to 0.329 s. GPU copy and kernel interval union changed from
0.400 to 0.375 s and from 1.640 to 1.640 s. Both comparisons reproduced
every recorded position byte for byte. This is a single fixed-order
control per depth on one device and runtime build. A production
configuration needs explicit numerical route identity and replicated
performance evidence before adoption. The option remains scoped to the
research processes.

A follow-up used the order rocBLAS, default, default, rocBLAS. All
eight depth/route observations reproduced their positional controls.
Full-depth windows were 1.118 and 1.144 s with the alternate route
versus 8.032 and 7.960 s with the default. Partial-depth windows were
4.545 and 4.350 s versus 7.468 and 7.549 s. This replicates the
host-path benefit for the LFM3 cohort. Wider model, context and
reference compatibility remain separate qualification questions.

Explicit inherited `ROCBLAS_USE_HIPBLASLT` and
`ROCBLAS_USE_HIPBLASLT_BATCHED` values now participate in benchmark
execution and hardware-plan cache identity. When both are unset,
MagicQuant uses the existing identity. This preserves the default
and prevents an explicitly routed experiment from reusing default
reference or measured-plan evidence under the same key.

The LFM3 result did not transfer to the revised Qwen4 mixed map.
The Qwen4 BF16-primary graph completed all 1,022 positions at depth
18 on the alternate BLAS route. Its coordinate digest matched, but
its trace digest changed to
`15271d26944c3e29d2abd0398ba83e3b5a2588916f756d620b1857e6f6d15f8a`.
Against the same retained default-route reference, mean KLD was
0.0212519788 versus 0.0208431027 for the established default-route
control. The evaluator loop took 53.250 s versus the prior Qwen4
53.389 s observation. Those timings establish no meaningful gain
in this fixed-order comparison. The harness rejected exact equivalence
and kept the attempt as isolated research evidence.

### Guarded carrier and native plan measurements

The ordinary Qwen4 capacity probe repeatedly crossed the workstation's
global memory or I/O pressure thresholds. A bounded qualification helper
can finish the existing carrier capacity and throughput measurements in a
separate scope, retain the completed plan, and then use the same production
native probe in a fresh scope. The carrier checkpoint is bound to the
execution-plan key and to the harness's verified file, configuration,
calibration and corpus identities. It remains provisional until the native
measurement succeeds and live input checks pass. The ordinary cache reader
still controls whether the combined plan can be reused.

The exact Q8 carrier completed. Two native-only attempts reached actual
18/42 offload before the guard intervened. The second reported 83.36 GiB
available RAM, full memory PSI avg10 of 10.46% and full I/O PSI avg10 of
19.75%. These samples show protected workload interruption under system
pressure. A native score, compatible ordinary reference and production
rehearsal are still pending.
