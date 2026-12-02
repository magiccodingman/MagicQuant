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

## Packed Qwen oracle and confirmation

The 81-cell factorial and 14-cell low-bit extension completed 95 unique measured cells without a build, preservation, or evaluator failure. The source cell needed no construction. Every evaluation verified all 701 untouched tensors, which include the 588 NVFP4 and scale payloads. The extension used IQ3_S and IQ2_S only after both roles passed explicit shape and emitted-type probes. These were research exact assignments without an imatrix.

The output head was more sensitive at low precision. With a Q4_0 head and native embedding, development KLD was 0.019003. Reversing roles gave 0.004074. At 1,098,210,944 bytes, IQ3_S on embeddings and IQ4_XS on the head gave 0.029866. Exchanging them raised KLD to 0.082899. Higher-fidelity formats showed a different sensitivity ordering. This supports separate role treatment.

A replay used 17 measured source and singleton seeds. It estimated KLD for 64 mixed pairs with 0.000170 MAE and 0.983 pairwise rank agreement on the development text. With measured sizes it identified the oracle winner at each of the five covered byte ceilings. Three more aggressive ceilings fell outside this replay because the low-bit extension had no corresponding singleton seeds. The Phase 1 production archive contains 12 observations and does not cover the expanded oracle. The replay measures an inexpensive ranking hypothesis and does not establish a production selection win.

| Development-selected allocation | Bytes | Fresh KLD | Fresh PPL |
| --- | ---: | ---: | ---: |
| Packed source | 2,043,860,608 | 0.000000 | 16.673735 |
| Q8_0 embedding and Q8_0 head | 1,460,426,368 | 0.002389 | 16.668247 |
| IQ4_NL embedding and Q6_K head | 1,229,483,648 | 0.006150 | 16.666229 |
| IQ4_XS embedding and Q5_K head | 1,178,433,152 | 0.008382 | 16.724171 |
| IQ4_XS embedding and IQ4_XS head | 1,129,813,632 | 0.019906 | 16.855784 |
| IQ2_S embedding and IQ2_S head | 998,540,928 | 0.208318 | 21.446081 |

The sub-gigabyte cell has the highest compression in the measured panel and materially worse fidelity. The 1.178 GB and 1.130 GB points trade extra compression for higher divergence. No holdout outcome was used to pick a new finalist.

The Phase 1 stock Q4_0/Q6_K and selected Q4_K/Q6_K payloads reproduced exactly across every tensor. The selected rebuild differed in the informational GGUF file-type field. On the new development text the stock comparison led 0.005286 to 0.006077. On fresh confirmation the direction reversed, 0.007019 against 0.005499, with the selected map leading on seven of eight approximate chunk comparisons. This supports corpus-dependent outcomes for the measured pair and gives no evidence that the selected output changed protected payloads. A stable release choice between nearby candidates needs separate confirmation.
