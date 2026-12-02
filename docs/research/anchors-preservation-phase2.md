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

The Phase 1 stock Q4_0/Q6_K and selected Q4_K/Q6_K payloads reproduced exactly across every tensor. The selected rebuild differed in the informational GGUF file-type field. On the new development text the stock comparison led 0.005286 to 0.006077. On fresh confirmation the direction reversed, 0.007019 against 0.005499, with the selected map leading on seven of eight approximate chunk comparisons. This supports corpus-dependent outcomes for the measured pair and gives no evidence that the selected output changed protected payloads. Direct replay of the original Phase 1 GGUFs reproduced both fresh KLD and PPL values through the logged precision. The file-type metadata change had no measured effect on this protocol. A stable release choice between nearby candidates needs separate confirmation.

## Gemma contextual transfer

The three coordinates are attention output, feed-forward down, and feed-forward up/gate. The designated donor was Q6_K, with actual per-tensor modes resolved before construction. The Q8 carrier's up/gate coordinate was effectively a no-op. Four nominal Q8 pairs differ only in that coordinate and yielded identical metrics. They were retained as matched controls, so request totals count labeled requests. The fitted replay uses development singleton deltas and the measured confirmation carrier as an intercept. Each row ranks four union masks on the same reference and carrier.

| Fresh BF16 target | Local MAE | Q8-transfer MAE | Pooled MAE | Local / transfer / pooled concordance |
| --- | ---: | ---: | ---: | --- |
| Q8_0 | 0.000095 | 0.000095 | 0.023567 | 1.00 / 1.00 / 0.40 |
| Q4_K_M | 0.003362 | 0.023878 | 0.002258 | 0.50 / 0.20 / 0.83 |
| Q4_0 | 0.004110 | 0.053184 | 0.029631 | 1.00 / 0.40 / 1.00 |

Both lower carriers favored the three-group union, which the local and pooled methods recovered. Q8 transfer picked attention output plus up/gate on both. Every singleton improved absolute BF16-relative KLD in both lower carriers. On Q8 the same changes yielded two regressions and one neutral result. For example, the up/gate change was 0 on Q8, −0.011028 on Q4_K_M and −0.028326 on Q4_0. Pooling helped Q4_K_M in this panel and raised prediction error for both other carriers. These are four-candidate rankings per carrier on a single independent text window. Rank ties from the Q8 no-op reduce the number of comparable pairs.

This supplies concrete false-negative examples for a hypothetical rule that rejects edits on the basis of Q8 signed damage before they are allowed into a lower context. It does not count false negatives for the deployed selection pipeline. The code audit leaves absolute-reference disqualification, PPL gating, variance thresholds and bounded rescue unchanged. Signed differences in the replay remain signed. Direct carrier KLD answers a separate distributional question, even when a replacement improves the native objective. The bounded experiment uses no learned restoration, rescue or search-loop winner selection.

| Fresh official-Q4 target | Local MAE | Q8-transfer MAE | Pooled MAE | Local / transfer / pooled concordance |
| --- | ---: | ---: | ---: | --- |
| Q8_0 | 0.002121 | 0.002121 | 0.010074 | 0.40 / 0.40 / 0.80 |
| Q4_K_M | 0.001669 | 0.032647 | 0.041071 | 0.83 / 0.40 / 0.00 |
| Q4_0 | 0.011581 | 0.046450 | 0.038026 | 1.00 / 0.40 / 0.83 |

On the official reference, each Q4_K_M singleton improved KLD while each Q4_0 singleton raised it. The lower-carrier local predictions recovered the best observed union for each reference. The Q4_0 official optimum among union masks was attention output plus feed-forward down. Its BF16 optimum included all three. With the stock carrier included, stock Q4_0 remained the best local official-reference match. The up/gate replacement on Q4_0 illustrates the distinct metrics: BF16-relative KLD changed by −0.028326, official-relative KLD by +0.031904, and direct local-Q4-relative KLD measured 0.050040. The evaluator uses compressed reference logits and can report tiny signed self-reference roundoff near zero.

## Gemma dual objectives and practical evidence

| Exact artifact | Bytes | Fresh BF16 KLD | Fresh official KLD | PPL |
| --- | ---: | ---: | ---: | ---: |
| Stock Q4_0 | 720,425,760 | 0.121841 | 0.046920 | 22.560014 |
| Q4_0 attention output and FFN down | 781,707,552 | 0.087874 | 0.087564 | 23.276545 |
| Stock Q4_K_M | 806,058,528 | 0.038270 | 0.175837 | 25.265658 |
| Phase 1 hybrid | 837,208,480 | 0.024199 | 0.155034 | 24.540104 |
| Q4_K_M attention output and FFN down | 840,653,088 | 0.017111 | 0.148812 | 24.093935 |
| Phase 1 hybrid | 914,035,360 | 0.011286 | 0.138112 | 23.895680 |
| Q4_K_M all groups | 995,924,256 | 0.008516 | 0.135103 | 23.755067 |
| Official Q4_0 | 1,003,541,152 | 0.124278 | 0.000000 | 22.795343 |
| Stock Q8_0 | 1,069,306,656 | 0.001471 | 0.122921 | 23.572268 |

The 841 MB artifact improved both KLD objectives against stock Q4_K_M and the older 837 MB hybrid at a size cost of 34,594,560 and 3,444,608 bytes respectively. Both development selection rules identified that same artifact, and it retained its joint improvement on fresh text. The 782 MB Q4_0 hybrid is a descriptive frontier example and illustrates a more even split between the two divergences at smaller size. It was identified from the measured confirmation panel and needs another independent window for a release claim.

The 12-task frozen greedy panel scored official Q4_0 at 10/12, stock Q4_0 and Q4_K_M at 8/12, and BF16, Q8, both prior hybrids and the new 841 MB artifact at 7/12. In this panel lower BF16 KLD did not imply higher task accuracy. The task counts and the official-versus-local tied-embedding and payload distinctions support preserving the official distribution as a separate research reference. Its provenance does not establish exactly why assignment reconstruction from the released master differs.

The common-space experiments used 26 development and 28 confirmation labeled requests per reference, holding the candidate subset and evaluator protocol fixed across carriers. The production evidence for native-policy search remains the prior end-to-end campaign. Under those original run settings, Q8 produced useful hybrids and the lower anchors produced no new retained hybrid. Phase 2 does not estimate the end-to-end discovery rate, prune recall, warm-run speedup, or superiority of any lower anchor under equal production search budgets.

## Conventional LFM3 regression

The conventional control applied the same two Q6_K donor groups from one source across Q8 and automatic Q4 carriers. All eight exact maps passed. On fresh text the Q8 pair saved 274,268,160 bytes and raised BF16 KLD from 0.001537 to 0.004476. In Q4_K_M the pair added 243,302,400 bytes and improved KLD from 0.072178 to 0.044285. Both singleton directions also reversed between carriers. The lower carrier's local edits buy fidelity with extra storage. This bounded two-group observation supports contextual qualification beyond QAT and leaves the previous LFM3 production frontier intact.

## Release scope and follow-up

The default Q8 anchor, independent preservation rules and native production evaluation reference remain intact. Explicit lower anchors still exclude higher ordinary candidate families and report unsupported-anchor resolution failures. Phase 2 applies effective-map deduplication in the packed research oracle. The controlled Gemma panel counts all requested masks, including the Q8 no-op controls. No new global pruning regime, external primary reference setting, or generic cross-anchor candidate deduplication is introduced.

The strongest follow-up is a matched production lower-anchor search comparing frontier recovery at a fixed request budget. Retain both QAT fidelity objectives independently. Qualify a successful-route receipt before permitting additional cross-plan benchmark reuse. Advanced packed-source and exact-map anchors still need complete baseline-state construction. A matched external packed runtime could separately establish activation and output parity.
