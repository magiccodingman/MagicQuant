# Discovery anchors and immutable tensor preservation, phase 2

The preserved Phase 1 head is `9733e4c6ff46d613dbd309bfe568baba2954ac7d` and the original main control is `2c9b18ad30ffdddfd0f3ee1faa62b1c6e47edd50`. See the [Phase 1 record](anchors-preservation.md) for the original end-to-end controls. This campaign tests the two eligible packed Qwen matrices directly and transfers matched Gemma edits across carriers.

## Preservation and evidence audit

Planning and compatibility need the protected names and types. They now skip payload hashing. Physical quantization and clone verification still compare source and output payloads plus recognized tensor options before publication. Inventory-only snapshots cannot satisfy verification. Ambiguous tensor-option maps fail certified reads. The mixed-format fixture verifies MXFP4 and NVFP4 selection, companion scales, malformed or changed options, mixed eligible tensors, selectors with no matches, and no mutable matrix. The real packed smoke also tests stale final-output markers.

Candidate and reference evidence retain actual file and corpus identities. The anchor setting alone can invalidate the derived combination store while leaving physical evidence compatible until a numerical execution plan changes. The plan fingerprint includes the measured carrier size, stable offload, topology and memory controls. Size anchors can change dynamic NGL, and runtime failure may select a fallback. A projected route alone cannot certify actual execution. The existing conservative reuse guard stays in place pending a measured-route proof. The Phase 1 full runs recorded native regeneration across the three plans despite matching nominal device and layer count.

Native, external and exact-map discovery anchors remain design candidates. The existing native source can be both the construction input and the evaluation reference. The combination engine expects a baseline with an isolation carrier and a concrete quantizer recipe. Treating a packed source as a simple built-in baseline would leave mutable types and protected inheritance unspecified. A native packed anchor needs a complete effective map and a measurable baseline state.

## Experimental protocols

The Qwen development grid controls every tensor except the embedding and output head, then verifies all immutable encoded bytes before evaluation. The Gemma panel applies three identical learned Q6_K donor patches in all eight subsets of the three edits across Q8_0, Q4_K_M and Q4_0 carriers. Only observed exact maps are accepted. BF16 and official-deployment reference distributions are measured separately. Signed KLD changes are preserved in the analysis, while absolute KLD and existing production pruning keep their existing semantics.

The archived Gemma sidecars expose a concrete reuse opportunity. For each of General, Code and Math, three distinct reference definitions produced one common byte hash across the three anchor plans. These witnessed outputs were interchangeable by content. Production reuse still requires an authenticated numerical route and artifact identity before skipping work. A future route receipt should bind the successful evaluator arguments, device, split, offload and runtime settings on each domain. It should record fallback separately from requested settings.

The local metadata microbenchmark read the same packed source in interleaved inventory and proof modes. Inventory skipped 792,725,024 protected bytes of hashing per read. Median end-to-end times were 9.700 seconds for inventory and 11.187 seconds for proof across three reads each. Concurrent workloads and Python startup contribute to both estimates.

The [vLLM kernel documentation](https://docs.vllm.ai/en/latest/features/quantization/kernels/) lists fallback paths where weights retain their encoding and activations use a different precision. A suitable independent packed runtime was unavailable in the prepared environment. The phase tests encoded preservation and llama.cpp behavior. Original compressed-tensors activation and runtime parity remain open.
