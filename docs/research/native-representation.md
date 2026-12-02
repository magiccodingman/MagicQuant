# Native Representation Preservation and Quantization-Aware Discovery

Some model creators train or tune weights for MXFP4, NVFP4, or another numerical representation. A tensor's format alone does not establish its training or calibration provenance. The owner reports successful historical manual preservation experiments. Their original inputs and measurements remain to be recovered.

## Proposed source contracts

Consider explicit CLI declarations for conventional high-precision, quantization-trained, quantization-aware, calibration-preserving, and hybrid per-tensor modes. The contract would identify source payloads and distinguish representation, training, and calibration claims. It would establish which tensors and associated scales are immutable, which can be mutated, and which original representations can be restored.

For a model genuinely post-trained in MXFP4 or NVFP4, the source format would be the authoritative native reference. Protected payloads would retain their scales and layout metadata. Mutation candidates would be explicitly eligible and bounded. A confirmed absence of eligible compression would be a valid result. Heavily calibrated assignments may warrant immutable tensors even when their format is technically convertible.

## Faithful conversion and verification

Investigate direct conversion from prequantized safetensors and lossless repacking where the destination supports exact preservation. Record encoded payload, scale, packing, and metadata identities. Verify numerical equivalence and output distributions under compatible runtimes. Fail explicitly when GGUF cannot represent the protected source faithfully. A dequantize-and-requantize path would require its own declared experiment and evidence.

Carrier selection and donor learning would respect immutable tensors. Isolation, damage detection, anomaly detection and rescue would compare only eligible changes on the source-relative reference. Restoration would recover original representations. Structural proposals and exact-map construction would carry protected payload identities, and frontier selection would use only compatible measured evidence. Quantizers, training processes and calibration algorithms retain their own responsibilities.

## Roadmap after PR #19

1. Larger dense and MoE models, including verification of the historical 27B anomaly and 35B KV rescue, expert-local mutations, and cross-architecture qualification.
2. Native representation preservation, including protected MXFP4/NVFP4 conversion and restricted source-relative discovery.
3. Adaptive calibration and evaluation, including imatrix stability, progressive evaluation and rare-discovery false exclusions.
4. Cross-model research reuse, including architecture-aware proposal ordering and a bounded comparison of more advanced ranking policies.
