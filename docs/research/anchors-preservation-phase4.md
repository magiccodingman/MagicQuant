# Contextual discovery and selection qualification

PR #20 Phase 4 started from `84fd36a8741a9c03ef5ee3d0c8009371ed3e8ce3`. The archived Phase 1–3 reports and evidence bundles remain separate, and all three checksum manifests were verified. The Phase 3, Phase 2, Phase 1, and original main refs are bundled together.

## Ten materialized Gemma rows

The original Q4_K_M arm's persisted DuckDB relation contains ten predictions. Two are protected virtual anchors, and two ordinary rows resolve to the stock lower anchor. The other six ordinary rows describe three distinct exact tensor-type maps, each expressible on either carrier. Layouts were reconstructed from the recorded source and emitted stock maps, verified after construction, and compared using the original General corpus, saved BF16 reference logits and pinned full offload. The replay matched the two stock benchmark values to logged precision. It rebuilt three maps and evaluated five, including the stock controls.

| Ranks | Exact layout relative to stock Q4_K_M | Actual bytes | Predicted KLD | Measured KLD | Original interior decision |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | Q8 stock | 1,069,306,656 | 0.002475 | 0.001902 | Protected |
| 2, 3 | Q8 FFN up/gate and down | 1,038,156,576 | 0.019369 | 0.017734 | Beyond the covered size windows and above the line |
| 4, 5 | Q8 FFN down | 882,885,408 | 0.028454 | 0.026062 | Predicted gain −0.000972 |
| 6, 7 | Q8 FFN up/gate | 961,329,696 | 0.029477 | 0.029563 | Predicted gain −0.012518 |
| 8 | Q4_K_M stock | 806,058,528 | 0.037786 | 0.037787 | Protected |
| 9, 10 | Q4_K_M stock aliases | 806,058,528 | 0.037831 | 0.037787 | Negative gain and near-anchor guard |

The prediction fit used 17 rows, alpha 0.996817, beta −0.0915726, and bit-stress threshold 12. Projection did not move these rows, and anomaly adjustments were zero. All five reconstructed sizes match the predictions. The two interior windows end at 898,195,373 and 990,332,218 bytes. The 882.9 MB point was the only distinct rejected map close to the prediction line. Its actual KLD beats the measured local interpolation. The Q8 campaign's 837,208,608-byte output at 0.024583 is smaller and lower-KLD under the same development protocol. This is a lower-arm missed opportunity and a linear-ranking limitation. It does not establish a defect in the default acceptance code.

The 840.7 MB laboratory hybrid uses a Q6_K donor for attention output and FFN down. Q6_K was absent from the Phase 3 Gemma learned and explicit recipe lists. The materialized variants instead alter Q8/Q4 FFN assignment. The laboratory map never reached prediction or acceptance. Revising the line would not create the missing mapping.

## Bounded interior confirmation

`candidate_selection.interior_near_miss_tolerance` is experimental and defaults to zero. Only an empty ordinary interior batch can use it. The best outside-the-line row within the configured tolerance is considered once per run. The size windows, near-anchor requirement, actual benchmark acceptance, deduplication by config and existing candidate eligibility remain active. A compatible existing measurement can satisfy the probe. The prospective experiment uses a tolerance of 0.0015 with the Phase 3 Q4 arm's 64-dispatch limit. It retains the absolute gates. Tolerance is an admission rule for measurement and does not loosen the measured acceptance line.

## Independent reference scoring

`scripts/score_reference.py` scores explicit candidates against a reference-only GGUF in an isolated research run. It validates architecture, context, output vocabulary and tokenizer metadata, records file and token-sequence identities, and keeps results outside production databases. It accepts matching converted Gemma artifacts and rejects the older official QAT export at preflight because ordered token data, token types, scores and tokenizer configuration differ. A fused score or automatic primary-reference change is not present. Full production adoption still needs separate native source and reference benchmark state and a validated token compatibility contract for the official GGUF.

## Restricted search, secondary context and stability

The three-axis Gemma replay derives both size and signed KLD from development singleton values, with mixed outcomes withheld. Byte error was zero for the measured pairs. Mixed KLD MAE in automatic Q4 was 0.002161 local and 0.021476 transferred. In explicit Q4_0 it was 0.015307 local and 0.065323 transferred. Local signed changes help prioritize the reachable maps, but conditional activation through the production sampler still needs measurements around the intended carrier and useful donors. The prior packed Qwen oracle resolves two exact axes and finds strong cap policies. The ordinary sampler stores learned recipe/group states and an exact-blanket isolation geometry, so the restricted source-relative rule stays in the lab.

A retrospective threshold of reported KLD standard error at least half the mean flagged one of the five Phase 3 packed exports. It flagged the same Q8 result previously traced to the last chunk. Three compatible repeats agree and the cause remains unresolved. There is no prospective estimate of false-positive repetition, so this signal remains research-only. No numerical route checks, artifact provenance, preservation gates, anomaly logic or restoration limits were weakened.

## Subsequent authoritative GGUF initiative

Track the owner-provided [LFM3-VL-2B QAD example](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/blob/main/LFM3-VL-2B-QAD-Q4_0.gguf) for a separate initiative. Investigate authoritative packed sources, exact source anchors, original-payload restoration, selective further compression, and projector compatibility there. Keep assignment learning, authoritative numerical inputs, evaluation-only artifacts and numerical weight transplantation distinct. Phase 4 does not begin those implementations or qualify that model.
