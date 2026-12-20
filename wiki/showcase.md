# Published MagicQuant models: results and reusable recipes

The [MagicQuant collection](https://huggingface.co/collections/magiccodingman/magic-quant) contains downloadable releases, model cards, and manifests. The published examples below were checked against pinned revisions on September 7, 2026. The recent research sections draw on recorded campaign evidence. All are existing measurements; this documentation update did not run new model benchmarks.

Sizes use decimal GB (1,000,000,000 bytes), rounded to two decimals. KLD values describe output-distribution divergence on each release's evaluation. They are not task-accuracy scores, and scores from different reference models or evaluation setups are not directly comparable.

## Release naming and maintainer policy

See [current file naming](../docs/publication-naming.md). Historical release tables keep their original numeric suffixes.

New precision-optimized source releases use the recommended **MagicQuant-QO** designation (Quantization-Optimized), followed by the source format when applicable, such as `MagicQuant-QO-NVFP4-GGUF`. The designation means that designated optimized source tensors are preserved while eligible tensors undergo further discovery. The maintainer generally selects one preferred optimized foundation per generation rather than publishing every format variant. This is a publishing preference, not a restriction on other users. Historical repository names below remain unchanged. See the [canonical naming and model-card guidance](../docs/manifests-and-cloning.md#recommended-release-naming).

## Discovery: a 35B MoE release

Qwen3.6-35B-A3B's ten-entry selection contains eight MagicQuant hybrids, a llama.cpp baseline, and an Unsloth-derived baseline. The complete survivor list shows both the low-divergence end and the storage savings that require larger fidelity sacrifices.

| Recipe | Size (GB) | KLD |
| --- | ---: | ---: |
| LM-Q8_0 | 36.90 | 0.004654 |
| MQ-Q6_K_1 | 31.59 | 0.005149 |
| MQ-Q5_K_1 | 29.19 | 0.005523 |
| MQ-Q5_K_S_1 | 26.33 | 0.006730 |
| MQ-Q4_K_M_1 | 24.82 | 0.007799 |
| MQ-Q4_K_M_2 | 22.32 | 0.011007 |
| MQ-IQ4_NL_1 | 20.89 | 0.013277 |
| MQ-IQ3_M_1 | 17.60 | 0.026330 |
| UD-IQ3_S | 13.68 | 0.068376 |
| MQ-IQ2_XXS_1 | 9.59 | 0.275130 |

Evidence: [pinned model card](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-MagicQuant-GGUF/resolve/6e1771746ee4c9194fe4e5c8bbe9f301efcfd2d5/README.md), [final survivor measurements](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-MagicQuant-GGUF/resolve/6e1771746ee4c9194fe4e5c8bbe9f301efcfd2d5/magicquant-manifest/magicquant.final-survivors.json), and [exact clone recipes](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-MagicQuant-GGUF/resolve/6e1771746ee4c9194fe4e5c8bbe9f301efcfd2d5/magicquant-manifest/magicquant.clone-configs.json).

The external baseline's measurements come from a local reconstruction of its tensor recipe. The original release links upstream for that download; these figures do not independently benchmark the provider's original artifact.

## Cloning: ten recipes on a related model

The uncensored variant by llmfan46 was rebuilt using the original release's ten configurations, including its external-derived baseline. Fresh clone measurements are listed below. The archived discovery measurements remain evidence about the source campaign; `magicquant.clone-benchmarks.json` supplies results for the new weights.

| Cloned recipe | Size (GB) | KLD against the target reference |
| --- | ---: | ---: |
| LM-Q8_0 | 36.91 | 0.004771 |
| MQ-Q6_K_1 | 31.59 | 0.005383 |
| MQ-Q5_K_1 | 29.19 | 0.006012 |
| MQ-Q5_K_S_1 | 26.33 | 0.007155 |
| MQ-Q4_K_M_1 | 24.82 | 0.007832 |
| MQ-Q4_K_M_2 | 22.32 | 0.010894 |
| MQ-IQ4_NL_1 | 20.89 | 0.013040 |
| MQ-IQ3_M_1 | 17.60 | 0.026825 |
| UD-IQ3_S | 13.68 | 0.068513 |
| MQ-IQ2_XXS_1 | 9.59 | 0.275805 |

Evidence: [pinned clone model card](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-Uncensored-MagicQuant-GGUF/resolve/aeead92caeffa71f045a58ae546e718c87c7111f/README.md) and [fresh clone benchmarks](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-Uncensored-MagicQuant-GGUF/resolve/aeead92caeffa71f045a58ae546e718c87c7111f/magicquant-manifest/magicquant.clone-benchmarks.json).

This demonstrates recipe reuse across related weights, not proof that the inherited recipes are optimal or that the two models have equivalent capabilities. Follow the [manifest and cloning guide](../docs/manifests-and-cloning.md) to prepare a compatible target, use `--source-repo`, or pin a manifest with `--source-json`.

## Specialized research: downward-only MXFP4 adaptation

The Qwen3.8-27B MXFP4 release starts from AMD's Quark AWQ MXFP4 checkpoint. It adapts recipes from a separate MagicQuant release using a strict downward-only storage policy: preserve a source tensor when the proposed replacement would not save space. This required specialized conversion work beyond ordinary CLI cloning.

| Artifact | Size (GB) | Storage saved | KLD against native MXFP4 |
| --- | ---: | ---: | ---: |
| Native MXFP4 reference | 18.89 | 0% | 0.000000 |
| MQ-IQ4_XS_1 | 14.98 | 20.70% | 0.000940 |
| MQ-IQ2_XXS_1 | 8.22 | 56.47% | 0.321797 |

The 14.98 GB artifact preserved all 496 native MXFP4 tensors byte-for-byte. The benchmark covers ordinary language logits; it does not establish vision or MTP quality. The reference is already quantized, so these scores do not measure divergence from BF16.

Eleven adapted recipes were tested; ten were published. The dominated `UD-IQ2_XXS` result remains documented but its GGUF was removed. Keeping failed evidence separate from downloadable selections makes the decision auditable.

Evidence: [pinned method and model card](https://huggingface.co/magiccodingman/Qwen3.8-27B-MXFP4-MagicQuant-GGUF/resolve/3ae9728099cc03206096d3ffeeb05e8d24b5f62c/README.md), [artifact metrics and publication status](https://huggingface.co/magiccodingman/Qwen3.8-27B-MXFP4-MagicQuant-GGUF/resolve/3ae9728099cc03206096d3ffeeb05e8d24b5f62c/magicquant-manifest/magicquant.final-survivors.json), and [benchmark scope](https://huggingface.co/magiccodingman/Qwen3.8-27B-MXFP4-MagicQuant-GGUF/resolve/3ae9728099cc03206096d3ffeeb05e8d24b5f62c/magicquant-manifest/magicquant.clone-benchmarks.json). Savings percentages are those reported by the release, before displayed sizes were rounded.

## Recent research: what can be saved without changing protected weights?

A controlled Qwen3-1.7B NVFP4 study explored 95 distinct layouts by changing only the embedding and output head. Every evaluation verified all 701 untouched payloads, including 196 NVFP4 weights and 392 companion scales. The following finalists were measured on fresh confirmation text.

| Allocation (embedding / head) | Size (GB) | KLD to packed source | PPL |
| --- | ---: | ---: | ---: |
| Original packed source | 2.044 | 0 | 16.674 |
| Q8_0 / Q8_0 | 1.460 | 0.002389 | 16.668 |
| Q4_K / Q6_K | 1.229 | 0.005499 | 16.668 |
| IQ4_XS / Q5_K | 1.178 | 0.008382 | 16.724 |
| IQ4_XS / IQ4_XS | 1.130 | 0.019906 | 16.856 |
| IQ2_S / IQ2_S | 0.999 | 0.208318 | 21.446 |

The roughly 40% storage saving at 1.229 GB is useful evidence for the preservation workflow. The sub-gigabyte layout illustrates the much larger fidelity sacrifice at the extreme end. These are research artifacts, not a published release or a guarantee that ordinary autonomous discovery will recover every candidate. The reference is the packed GGUF, not BF16; encoded equality does not establish cross-runtime activation parity or task equivalence.

Evidence: [Phase 2 exact-map study](../docs/research/anchors-preservation-phase2.md), [Phase 3 prospective singleton proposals](../docs/research/anchors-preservation-phase3.md), and [final preservation qualification](../docs/research/anchors-preservation-closure.md).

## Recent research: a small model at concrete byte ceilings

The LFM3-1.7B qualification compared 36 unique artifacts on a frozen panel. The table below selects several points from the General-domain fixed-ceiling results. Some are stock recipes, some are reconstructed external recipes, and some are research-generated MagicQuant variants.

| Ceiling (decimal MB) | Best measured candidate in the panel | Actual MB | General KLD |
| --- | --- | ---: | ---: |
| 750 | Stock IQ3_XXS | 749.89 | 0.404131 |
| 900 | Calibrated Q3 restoration | 877.09 | 0.164996 |
| 925 | Structural Q3 pair | 924.08 | 0.150633 |
| 975 | IQ4 compression probe | 965.46 | 0.126945 |
| 1000 | Reconstructed external IQ4 recipe | 997.30 | 0.075776 |
| 1200 | MagicQuant balanced | 1188.62 | 0.034032 |
| 1500 | MagicQuant high fidelity | 1459.38 | 0.006626 |

A named recipe is not inherently the winner, and low-bit trade-offs can be steep. The full research record separates General, Code and Math results and includes a bounded generation sanity check; it does not establish production task or device qualification. The structural and calibration proposals are research results, not universal automatic features.

Evidence: [complete Phase 5 research record](../docs/research/phase5.md) and [machine-readable observations](../docs/research/evidence/phase5-observations.json).

## The original worked example remains available

The [original research overview](overview.md) retains the 4B survivor table, tensor-group recipe breakdown, nonlinear-trade example, methodology diagram, and context and GPU scheduling discussion. The project README draws on that material and links here for newer published results.

Its MQ-Q5_K_1 comparison uses the displayed values: `(2.88 / 2.73 - 1) × 100 ≈ 5.5%` additional storage and `(1 - 0.006632 / 0.009839) × 100 ≈ 32.6%` lower KLD. The [survivor-selection guide](docs/Nonlinear-Winners-And-Survivors.md) explains why a useful interior trade can deserve publication.

For the same example, linear interpolation at 2.88 GB between the UD-Q5_K_XL and LM-Q6_K anchors gives `0.009839 + (2.88 - 2.73) / (3.08 - 2.73) × (0.004640 - 0.009839) ≈ 0.007611`. The measured `0.006632` is about 12.9% below that reference line.
