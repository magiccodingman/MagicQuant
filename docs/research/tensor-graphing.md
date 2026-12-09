# Tensor graph selected-load qualification

A fresh selected process may score a candidate without serializing another
standalone GGUF. Its recipe names the exact authoritative primary and every
effective tensor payload. The selected loader currently qualifies one dense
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

The ordinary discovery scheduler still uses standalone benchmarking. Scheduler
integration requires dispatch, ordinary fallback and measured selection under
the production benchmark contract. LFM3 evidence does not qualify Qwen4 or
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

The current verification does not yet recompute the final frontier from fresh
scores or adjudicate decision-sensitive near ties. Selected score dispatch
also remains separate from the ordinary production scheduler.
