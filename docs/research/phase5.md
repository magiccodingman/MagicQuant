# Phase 5 LFM3 release qualification

Phase 5 continues from verified checkpoint `d9afbd4`. It separates development selection, independently frozen fidelity measurement, and constrained generation. LFM3 is a useful deployment candidate and a bounded small-model research case. Results support decisions within the reported conditions.

## Protocol

- GPU 0 and the pinned llama.cpp revision `e5cd6e34ba1070a3e39c49d2388d7f188ef4fe35` were used for inference. The native BF16 file and full calibration came from the established LFM3 campaign.
- The development sweep covers IQ2, Q2, IQ3, Q3, IQ4, Q4, Q5, Q6 and Q8 stock layouts. The prospective structural batch ranks whole tensor families and early, middle or late blocks by actual payload-delta estimates. It protects inherited high-precision assignments and deduplicates complete maps before building.
- The initial structural allowance is eight proposals across IQ3 and Q3 restoration and IQ4 compression. A separate policy allows at most two nonoverlapping pairs after positive singles. The candidate must satisfy the actual byte ceiling to receive the pair evaluation. Map parity is checked on every exact build.
- The calibration pilot holds native source and tensor assignments fixed while varying full, leading 24, leading 64 and shifted 64 matrices. Development selection and calibration never use final audit outcomes.
- General comparison uses four fresh WikiText article blocks filtered against earlier corpora. Code and Math each use two generated text blocks. Every artifact is compared on two matched chunks per block using native producer references. KLD and PPL are equally weighted within each domain.
- Short synthetic generation is tested separately with fixed prompts, embedded chat template, zero temperature, and exact scoring. Device-memory samples and process high-water marks have distinct scopes.

## Initial research observations

The IQ3_XXS stock layout fit 750 MB at 749,887,776 bytes. Q2_K used 750,154,784 bytes and had higher development KLD. The differing tensor layouts explain why nominal bit labels are insufficient for a deployment byte cap.

The frozen structural policy generated short-convolution input and output changes as well as FFN families or depth bands. The repository helper reproduced the eight exact maps. Two IQ4 compression probes reached 965,456,416 bytes and raised development KLD from 0.147751 to 0.171539 and 0.182766. They expose a clear local size/fidelity trade-off. Structural proposal generation remains research-only.

See the [pre-merge audit](phase5-audit.md), [native representation proposal](native-representation.md), [previous campaign](phase4.md), and [mechanism rationale](mechanisms.md).

The expansion accepted two nonoverlapping pairs. A stock-IQ3_S short-convolution-output plus FFN-down composition reached 914,514,720 bytes and 0.228931 development KLD. The manual-Q3 neighborhood's early FFN-up plus short-convolution-output pair reached 924,075,552 bytes and 0.209276, versus its 877,086,240-byte incumbent at 0.220742. This is fidelity purchased with additional bytes. One isolated IQ3 short-convolution-input probe slightly worsened KLD. The strongest development signals remain subject to the fresh panel.

## Controlled calibration

| Fixed map | Actual bytes | Full KLD | 24 chunks | 64 chunks | Shifted 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 4 embeddings and attention KV | 830,800,672 | 0.264705 | 0.228570 | 0.258884 | 0.254542 |
| Historical manual Q3 restoration | 877,086,240 | 0.220742 | 0.212507 | 0.213322 | 0.215774 |

All eight builds preserved the complete map and exact file length for their recipe. Development favored the 24-chunk matrix in both tested maps. All matrices derive from the same calibration lineage, so the result does not warrant a different production default or a general claim about optimal calibration length.

## Final structural and calibration interpretation

The 924,075,552-byte Q3 structural pair improved on the previous 877,086,240-byte restoration in General and Code, while its Math KLD was slightly higher. This is an additional-fidelity option under 925 MB rather than strict dominance. The 965,456,416-byte IQ4 compression probe occupied a useful intermediate point under 975 MB. The normalized Bartowski IQ4 layout was strongest under 1,000 MB.

The 24-chunk calibration variants retained their General advantage in the fresh panel, with smaller gains than in development. For the 830,800,672-byte embeddings/KV map, General KLD changed from 0.234976 to 0.233711 and Code KLD changed from 0.0413895 to 0.0429365. For the 877,086,240-byte historical Q3 map, General KLD changed from 0.167277 to 0.16499575. These domain-specific outcomes support keeping both matrix identities and the full-calibration default.

## Generation sanity check

The preliminary model-default thinking arm exhausted the 96-token budget on six native prompts before returning a visible answer. Native passed 2 of 8. The matched direct-answer arm used the documented template flag `enable_thinking=false` with the same prompts, temperature, seed, and response limit. Native passed 7 of 8. Across 13 direct-answer artifacts, scores ranged from 6 to 7 of 8. The native arithmetic answer was numerically correct and failed the exact integer-only constraint. This panel discriminates output-format behavior under a compact response budget and does not establish production readiness for complex tasks.
## Unified final panel

The frozen panel completed comparisons for 36 unique artifact identities. Results below use the same native references and two matched evaluator chunks per block. Each domain is reported separately.

| Deployment role | GGUF | Actual bytes | General KLD | Code KLD | Math KLD |
| --- | --- | ---: | ---: | ---: | ---: |
| Maximum fidelity | native | 3,466,626,400 | 0.000000 | 0.000000 | 0.000000 |
| High fidelity | stock-Q8_0 | 1,846,238,752 | 0.001977 | 0.000456 | 0.000358 |
| Balanced | stock-Q5_K_M | 1,258,663,456 | 0.020340 | 0.004329 | 0.003298 |
| Compact | stock-Q4_K_M | 1,099,628,064 | 0.061946 | 0.015088 | 0.016670 |
| Aggressive | cal-Q3_K_M-prefix24 | 877,086,240 | 0.164996 | 0.025517 | 0.033539 |
| Extreme | stock-IQ3_XXS | 749,887,776 | 0.404131 | 0.075902 | 0.067973 |

### General winners at fixed ceilings

| Decimal MB | Candidate | Actual bytes | General KLD |
| ---: | --- | ---: | ---: |
| 750 | stock-IQ3_XXS | 749,887,776 | 0.404131 |
| 800 | stock-IQ3_XXS | 749,887,776 | 0.404131 |
| 825 | mq-embedding-single | 820,060,960 | 0.246167 |
| 850 | map-q3 | 847,300,128 | 0.192758 |
| 875 | map-q3 | 847,300,128 | 0.192758 |
| 900 | cal-Q3_K_M-prefix24 | 877,086,240 | 0.164996 |
| 925 | restore-q3-pair | 924,075,552 | 0.150633 |
| 950 | restore-q3-pair | 924,075,552 | 0.150633 |
| 975 | compress-iq4-1 | 965,456,416 | 0.126945 |
| 1000 | map-iq4 | 997,303,840 | 0.075776 |
| 1100 | stock-Q4_K_M | 1,099,628,064 | 0.061946 |
| 1200 | mq-balanced | 1,188,621,856 | 0.034032 |
| 1350 | stock-Q5_K_M | 1,258,663,456 | 0.020340 |
| 1500 | mq-high | 1,459,382,560 | 0.006626 |
| 1850 | stock-Q8_0 | 1,846,238,752 | 0.001977 |

### Practical evaluation

- native passed 7 of 8 completed synthetic prompts.
- stock-IQ3_XXS passed 6 of 8 completed synthetic prompts.
- stock-Q4_K_M passed 7 of 8 completed synthetic prompts.
- stock-Q5_K_M passed 7 of 8 completed synthetic prompts.
- stock-Q8_0 passed 7 of 8 completed synthetic prompts.
- map-iq4 passed 7 of 8 completed synthetic prompts.
- mq-high passed 7 of 8 completed synthetic prompts.
- mq-balanced passed 7 of 8 completed synthetic prompts.
- mq-attn-pair passed 6 of 8 completed synthetic prompts.
- mq-compact-pair passed 7 of 8 completed synthetic prompts.
- cal-Q3_K_M-prefix24 passed 6 of 8 completed synthetic prompts.
- restore-q3-pair passed 6 of 8 completed synthetic prompts.
- compress-iq4-1 passed 7 of 8 completed synthetic prompts.

The selected operating points use 1,850, 1,350, 1,100, 900 and 750 MB ceilings alongside maximum-fidelity native BF16. The task panel is a bounded local sanity check. Production workloads and target runtimes require their own validation.

The [machine-readable observations](evidence/phase5-observations.json) hold per-block measurements, family and combined frontiers, hashes, and protocol identities. The standalone production PDF and comprehensive research PDF retain the full tables and are available with the local evidence bundle.
