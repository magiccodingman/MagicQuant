# Experimental scratch overlap

The Phase 2 matched microbenchmark supported attempting overlap. The original scratch semaphore coupled file writing to residence through benchmarking even though CPU and GPU scheduling already use separate capacity gates.

Phase 3 splits the writer and artifact ownership for ordinary quantization samples with one scratch root. A unique directory and an open-owner marker protect the artifact through persistence and disposal. After the quantizer returns and closes its output, a header and size check precede writer release. Residence remains bounded by two slots and conservatively reserves twice the source file size per admitted sample. Failed builds, invalid publications, cancellation and normal disposal return their permits. Current CPU thread allocation, evaluator slots, evidence definitions and default control are preserved.

The bounds apply within one service. Use a dedicated physical scratch location for another process. Free-space sampling cannot reserve disk blocks from unrelated applications. The reservation covers expected GGUF output with headroom and publication rejects oversize output. Abrupt process termination relies on the existing stale-cleanup path, which preserves a lease owned by a live overlap process. Multi-root overlap and exclusive volume-wide byte reservation remain open.

Measure elapsed time and the existing stage and lease sidecars under identical task sets. Include cold outputs, compare measured evidence and artifact identity, and record whether CPU and GPU process spans actually overlap. A release that changes no scores may still require different memory and I/O budgets.

## Phase 3 cold-output comparison

The same comparison binary ran LFM3-1.7B in dedicated control and overlap directories. Each arm had 27 recorded quantization/benchmark stages. The profile used Q8_0, Q4_K_M and IQ4_XS with one ROCm device and one scratch root. It kept the full calibration matrix and native inputs fixed, and omitted external candidates and late anomaly expansion from both arms.

| Measurement | Control | Experimental |
| --- | ---: | ---: |
| Pipeline elapsed seconds | 998.84 | 795.92 |
| Median scratch wait seconds | 20.60 | 0.67 |
| Median build/preparation seconds | 10.57 | 10.60 |
| Median General evaluator seconds | 7.68 | 6.22 |
| Sampled maximum scratch GGUF bytes | 3,261,816,352 | 6,523,632,704 |
| Sampled simultaneous quantizer/evaluator observations | 0 | 32 |
| Strict frontier coordinates | 11 | 11 |

All six exported GGUF byte hashes, complete tensor maps and scores matched. Across 27 matching benchmark names the measured bytes, KLD, PPL, recipe and artifact digest matched. The native reference logits hashes matched for General, Code and Math. Evidence IDs differed because the execution fingerprint includes hardware-probe timing fields. The physical slots and offload limits matched. Keep the existing identity protection until separating timing telemetry from execution-defining settings can be tested across materially different topologies.

This ordered comparison ran once per arm. Resource sampling started partway through the control and captured host-wide GPU activity. The overlap arm took about 20% less wall time while peak sampled GGUF residency doubled. The result supports keeping the opt-in and repeating the comparison for other workload sizes. A multi-root design with volume-wide admission needs separate qualification.

Phase 4 adds native child-process failure and cancellation fixtures both before publication and while a published artifact is resident. They check that the artifact remains available until the lease exits and that later acquisitions can use the writer and resident permits. Each storage service keeps its own reservation counters. Different processes must use separate scratch roots and leave enough aggregate device headroom. Separate directories on the same filesystem still compete for its free space and bandwidth. The live capacity check cannot reserve physical blocks against other writers.
