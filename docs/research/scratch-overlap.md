# Experimental scratch overlap

The Phase 2 matched microbenchmark supported attempting overlap. The original scratch semaphore coupled file writing to residence through benchmarking even though CPU and GPU scheduling already use separate capacity gates.

Phase 3 splits the writer and artifact ownership for ordinary quantization samples with one scratch root. A unique directory and an open-owner marker protect the artifact through persistence and disposal. After the quantizer returns and closes its output, a header and size check precede writer release. Residence remains bounded by two slots and conservatively reserves twice the source file size per admitted sample. Failed builds, invalid publications, cancellation and normal disposal return their permits. Current CPU thread allocation, evaluator slots, evidence definitions and default control are preserved.

The bounds apply within one service. Use a dedicated physical scratch location for another process. Free-space sampling cannot reserve disk blocks from unrelated applications. The reservation covers expected GGUF output with headroom and publication rejects oversize output. Abrupt process termination relies on the existing stale-cleanup path, which preserves a lease owned by a live process. Multi-root overlap and exclusive volume-wide byte reservation remain open.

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

## Release follow-up artifact ownership

Stale cleanup checks the owning PID for ordinary and overlapping leases. New markers include process start time so cleanup can recognize a PID recycled for a visibly newer process. Legacy markers use the lease creation timestamp when present. A PID-only legacy marker is retained while the PID is live. Unreadable or malformed markers and folders without a published marker are conservatively retained. These may need manual cleanup once their owners are known to have exited. Cleanup leaves empty model namespaces in place so a concurrently created lease can publish its marker safely.

This protection covers processes on the same host with access to the same PID namespace. The scheduler's writer gates and reservations remain process-local. Use separate scratch roots for concurrent campaigns and allow for combined disk usage when they share a volume. The qualified overlap configuration still uses one effective scratch root.

## Tensor Graphing writer claim

On Linux, MagicQuant scratch writers now also claim a kernel-managed abstract
socket keyed by the resolved disk and effective Unix user. Instances in the
same network namespace using separate scratch directories for partitions on
the same detected disk compete for one claim. The kernel releases the claim
on process exit and no lock file needs cleanup. The process-local writer gate
still applies on other systems. Layered volumes with multiple backing disks
and isolated namespaces require deployment-specific validation.

Writer exclusion and aggregate storage reservation are separate. Live
reservation counters still apply per service. Completed artifacts may remain
resident while another writer has the device, and other programs can use
available space independently. This change does not extend the qualified
single-root overlap policy.

Standalone recipe export and conventional release reconstruction also acquire
the destination disk's writer claim. A benchmark scratch lease already holding
that claim remains responsible for releasing it. Direct conventional exports
stage on the destination filesystem, verify construction and rename the result
into place. A failed construction leaves an existing destination available.
The success marker follows the completed rename.

A published resident contributes to filesystem usage immediately. Admission for
the next same-disk writer checks current free space under the writer claim and
does not subtract the earlier reservation again. The independent resident
permit still bounds the number of temporary GGUFs waiting for or undergoing
evaluation.

## Capacity-based admission

On Linux, ordinary candidate construction can admit multiple temporary
artifacts against a shared budget for each detected physical device.
Set `hardware.scratch_capacity_multiplier` to a decimal of at least
`1.0`. The default budget is the authoritative standalone source size.
The scheduler reserves the predicted peak until the artifact is cleaned
up. Each filesystem is also checked independently for available blocks.
Published artifacts remain charged to the device budget while their
allocation is already reflected in the filesystem's free-space reading.

The process holds the existing device claim while any capacity reservation
is live. Writers in other processes or non-participating MagicQuant paths
wait for that claim. External applications can still allocate blocks on
the filesystem. Unpublished reservations are outstanding in the filesystem check after
crediting blocks that the owned output file has already allocated. If the
filesystem cannot provide the allocation, the original conservative
estimate applies. A single oversized estimate can
run on an otherwise unreserved device if its filesystem can fit it.
Publication rejects an underestimated artifact and cleanup releases its
reservation. Legacy leases without an estimate retain the prior writer
rules.

Calibrated durable pack construction uses the same capacity ledger while its
private staging file exists. Publishing atomically moves the file into the
inventory pack directory before registering its source and bindings. A
published pack consumes actual filesystem space and has no temporary
reservation. An interrupted publication can be adopted if an independently
reproduced pack has the same full digest.

Run `scripts/research/audit-tensor-inventory-retention.py INVENTORY --pack-root PACKS`
to inspect registered paths, reference counts and candidate missing backings.
A pack may still be referred to by a separate inventory or a retained
qualification receipt. The audit treats unindexed and partially written
files as ownership questions. It reports candidates for investigation and
does not delete inventory data.
