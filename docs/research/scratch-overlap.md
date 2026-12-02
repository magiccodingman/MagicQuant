# Experimental scratch overlap

The Phase 2 matched microbenchmark supported attempting overlap. The original scratch semaphore coupled file writing to residence through benchmarking even though CPU and GPU scheduling already use separate capacity gates.

Phase 3 splits the writer and artifact ownership for ordinary quantization samples with one scratch root. A unique directory and an open-owner marker protect the artifact through persistence and disposal. After the quantizer returns and closes its output, a header and size check precede writer release. Residence remains bounded by two slots and conservatively reserves twice the source file size per admitted sample. Failed builds, invalid publications, cancellation and normal disposal return their permits. Current CPU thread allocation, evaluator slots, evidence definitions and default control are preserved.

The bounds apply within one service. Use a dedicated physical scratch location for another process. Free-space sampling cannot reserve disk blocks from unrelated applications. The reservation covers expected GGUF output with headroom and publication rejects oversize output. Abrupt process termination relies on the existing stale-cleanup path, which preserves a lease owned by a live overlap process. Multi-root overlap and exclusive volume-wide byte reservation remain open.

Measure elapsed time and the existing stage and lease sidecars under identical task sets. Include cold outputs, compare measured evidence and artifact identity, and record whether CPU and GPU process spans actually overlap. A release that changes no scores may still require different memory and I/O budgets.
