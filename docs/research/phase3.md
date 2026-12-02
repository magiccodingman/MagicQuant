# Phase 3 campaign

## Questions and controls

Can exact-map restoration reach a region outside the ordinary carrier tuples, and can an ordinary single-root quantizer overlap evaluation without losing fidelity or artifact identity? The [scratch study](scratch-overlap.md) and [consolidated ledger](ledger.md) preserve the control and prior findings.

The scheduler was tested as a separate opt-in change. It ran a matched LFM3-1.7B profile with three stock learning baselines, one GPU, and the full importance matrix. Exact-map restoration used the full matrix, a Q3_K_M donor incumbent, and three bounded binary axes. The state machine screened up to three single mutations, confirmed up to two, and expanded up to two pairs under a 900,000,000-byte cap and a 0.001 minimum development gain. Discovery and validation used separate text and pinned references. A final eight-article audit was scored after freezing the finalist. These budgets define the experiment and need independent qualification before setting defaults.

## Exact-map results

| Recipe | Bytes | Discovery KLD | Validation KLD | Fresh mean KLD |
| --- | ---: | ---: | ---: | ---: |
| Normalized Q3 incumbent | 847,300,128 | 0.250601 | 0.168390 | 0.200059 |
| Q4 short-convolution input and attention-output restoration | 877,086,240 | 0.224712 | 0.152028 | 0.179145 |
| Q4 short-convolution input and boundary FFN-down restoration | 879,519,264 | 0.232726 | 0.157194 | Unscored after finalist selection |

The finalist was the previously observed Phase 2 map. It scored lower on all eight fresh articles. The mean paired KLD difference was -0.020913 (article-bootstrap descriptive 95% interval -0.024979 to -0.017346). Raw bartowski Q3 averaged 0.201425 at 847,300,160 bytes. The normalized stock Q3 comparison averaged 0.215090 at 914,899,744 bytes, above the cap. The novel boundary pair met the cap and improved both development partitions relative to the normalized incumbent. The prior smaller joint map dominated it in both.

## Qwen3.5-2B transfer check

The Phase 2 exact-map artifacts were verified by content and measured on four new articles against new model-specific BF16 references. The IQ4_XS incumbent averaged 0.033424 KLD at 1,240,274,176 bytes. Attention-output restoration averaged 0.030593 at 1,248,761,088 bytes. Joint attention-output and FFN-down restoration averaged 0.022927 at 1,339,692,288 bytes. This extends confirmation to another small dense architecture. Earlier 27B and 35B studies remain historical evidence with their own protocols.

## Reproduction

Use the [exact-map commands](../discovery-lab.md#stage-conditional-restoration), [measurement evidence](../measurement-evidence.md), and [scratch settings](../configuration.md), starting from the Phase 2 checkpoint `09f01d0`. Keep the model weights, source quantization maps, matrix, article hashes and actual runtime topology identical. The compact [observations](evidence/phase3-observations.json) include digests, the selected exact map, timing and measured outcomes. The external Phase 3 results bundle retains the original run commands and full experimental ledger. The [historical MoE manifest](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-MagicQuant-GGUF/resolve/6e1771746ee4c9194fe4e5c8bbe9f301efcfd2d5/magicquant-manifest/magicquant.bad-trades.json) is checksum-verified against the November review.

## PPL-floor physical analogue

The retrospective 0.05-point floor exposes a Q5_K FFN-down state and the historical Qwen KV witness. The Phase 3 analogue applies Q5_K_M and Q6_K FFN-down tensor assignments to two normalized LFM3 surrounding maps, with unchanged source and matrix. All eight partition measurements completed. The Q5 version saves 25,067,520 bytes in both contexts and has higher discovery and validation KLD. Validation cost is 0.000206 in the IQ4 context and 0.001262 in the Q4 context. An exact byte cap can still make the Q5 option relevant. These two comparisons provide no basis for a universal denominator floor or for assuming that the observed isolated ratio represents application-scale damage.
