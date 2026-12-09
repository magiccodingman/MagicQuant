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
