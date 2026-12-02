# Phase 4 autonomous adaptive discovery

This campaign continues draft PR #19 from `e1de353039e0cfa1d85b37574547ff3bd551c596`. Phase 1 and Phase 2 checkpoints remain addressable, and Phase 3 is tagged locally as `phase4/phase3-pr19-20261201` and preserved as a verified bundle. See [Phase 3](phase3.md) for the manual exact-map result, the original infrastructure comparison, and its evaluation boundary.

## Policy and controlled settings

The experimental production pass runs after ordinary prediction, validation, and late contextual rescue. It looks for a reconstructible 1–4-bit incumbent followed by a better measured frontier point. It ranks gaps by fidelity gain per byte and prioritizes learned donor groups near the incumbent's nominal bit range. The production vocabulary is existing group slots. The prior Q3 witness also uses a short-convolution exception, which only the exact-map lab expresses at present.

Under the default experimental budget, a stock incumbent may require one matched rebuild, followed by up to three singles and up to two pairs. Pairs require a single within the next measured byte ceiling whose gain exceeds the existing KLD epsilon. All requested measurements use the ordinary General evaluation and preserve compatible evidence independently from release spacing. Each run records construction keys, configuration keys, reuse decisions, job outcomes, and elapsed time. A current repository measurement can satisfy a matching proposal, and earlier compatible conditional aliases can prevent a redundant construction. The optional shared allowance covers new late rescue and restoration requests, with rescue receiving the first opportunity. It leaves ordinary search and earlier anomaly or synergy stages outside the allowance.

The pinned LFM3 evaluation uses the existing full imatrix and llama.cpp revision `e5cd6e34ba1070a3e39c49d2388d7f188ef4fe35`. GPU work is serialized on GPU 0. The low-bit qualification introduces stock IQ3_S and a Bartowski IQ4_XS donor alongside high-fidelity controls. Q8_0 remains the ordinary carrier. The separate scheduling comparison keeps Phase 3's smaller baseline set and reverses arm order. Runs use distinct application state and the same starting references, with ordinary OS cache behavior.

## Historical and deferred work

Phase 3's 877,086,240-byte Q3 recipe improved validation KLD from 0.168390 to 0.152028. The new held-out protocol tests that frozen historical artifact against its starting plan, stock Q3 and raw Bartowski Q3. It addresses reproducibility of the known restoration. Prospective discovery effectiveness requires a frozen policy to reach and measure a previously unseen candidate.

The historical 35B MoE KV witness saved 5,079,040 bytes and lowered isolated KLD from 0.004491 to 0.004395. One denominator floor also retained a worse-KLD LFM3 option. The existing scoped rescue path checks favorable size/KLD evidence and honors global damage decisions. A larger-model contextual retest requires matching native, donor, evaluation, reference, and calibration inputs. Nearby model directories alone do not establish that match.

Calibration, short-screen promotion, structured layer mutations and alternative search algorithms retain the earlier research boundary. Group-based restoration does not claim the capabilities of the exact-map lab, and scheduling remains opt-in pending qualification. See the [mechanism rationale](mechanisms.md), [ledger](ledger.md), [configuration](../configuration.md), and [owner questionnaire](owner-questions.md).

## LFM3 results

The production run began from an isolated copy of the completed overlap arm's compatible benchmark state. It added stock IQ3_S and a Bartowski IQ4_XS donor while leaving the ordinary Q8 carrier in place. The planner chose the interval from stock IQ3_S at 854,876,960 bytes and 0.264818 General KLD to the rebuilt Bartowski donor at 997,303,840 bytes and 0.084576. It applied learned embeddings, attention-query and attention-KV assignments as singles. Their bytes and KLD qualified all three for potential expansion. The strongest single, attention KV, seeded two pairs.

| Configuration | Bytes | General KLD |
| --- | ---: | ---: |
| Stock IQ3_S and matching full-map rebuild | 854,876,960 | 0.264818 |
| Embeddings | 820,060,960 | 0.259653 |
| Attention query | 859,562,784 | 0.262037 |
| Attention KV | 865,616,672 | 0.235021 |
| Embeddings and attention KV | 830,800,672 | 0.232789 |
| Attention query and attention KV | 870,302,496 | 0.231004 |

The conditional stage spent 350.44 seconds on one rebuild, three singles and two pairs. All six requests completed with compatible full General truth. No recipe alias required a separate physical request in this trial, and the contextual rescue queue was empty. The embeddings-plus-KV route saved 24,076,288 bytes and 0.032029 KLD relative to stock. The attention-query-plus-KV route improved KLD by 0.033814 at the 900 MB ceiling. Best archive KLD at the tested 1.00, 1.10, 1.20 and 1.50 GB ceilings stayed the same when the new restoration rows were included. No measured configuration reached 800 MB.

The embeddings donor used Q5_K where the stock IQ3_S file assigned Q6_K to the large tied token embedding. This explains the counterintuitive size improvement from the nominally higher-bit donor. At the measured General context, the embeddings-plus-KV mixed contrast was +0.002933 relative to the additive estimate. The pair still improved quality and size versus stock.

## Reverse-order scheduling repeat

Control took 895.47 seconds and overlap took 759.77 seconds, a 15.15% reduction. Phase 3 measured 998.84 and 795.92 seconds respectively with the opposite order. Phase 4 matched all 27 measurement identities and artifacts, all 11 strict size/KLD coordinates and all six release entries. Raw probe timing samples differed, while the actual ordered slots and all native reference-logit byte hashes matched. Repository verification ran during parts of the matched campaign and host page caches were left in their ordinary state. These are two matched LFM3 pipeline comparisons. The scheduling experiment remains an opt-in.

## Independent evaluation of the historical Q3 recipe

Eight WikiText-103 article blocks were selected with article text overlap filtered against earlier campaign inputs. Native references were regenerated per article and comparators used four matched chunks each. The frozen Phase 2 Q3 restoration at 877,086,240 bytes averaged 0.183580125 KLD, compared with 0.2002775 for its original incumbent and 0.200666 for raw Bartowski Q3. It beat its incumbent on seven of eight articles. Stock Q3 measured 0.212723 at 914,899,744 bytes, above the original 900 MB limit. This is independent text for a previously chosen exact-map recipe, distinct from the production-discovered IQ3_S group swaps.

## Independent evaluation of the new configurations

The byte-exact stock rebuild and the two measured pairs were evaluated on four fresh articles, with four chunks per article and separate producer-proven references. Audit selection used the best new result under 900 MB and the best distinct new result no larger than stock. Both exported pair files matched the stored benchmark digests. The audit reconstructed the stock control from the logged full map and matched its digest. Stock and its full-map rebuild had the same GGUF digest.

| Configuration | Mean fresh-article KLD | Wins against stock |
| --- | ---: | ---: |
| Stock IQ3_S | 0.23613000 | Reference |
| Embeddings and attention KV | 0.21947125 | 4 of 4 |
| Attention query and attention KV | 0.21144875 | 4 of 4 |

The four-article Qwen3.5-2B replay used the same fresh article selections but separate Qwen native references. Its frozen base, attention-only recipe and joint recipe averaged 0.033291, 0.03050675 and 0.02292075 KLD respectively. This extends the earlier exact-map result to fresh text. The production policy and its overhead were qualified only on LFM3.

See the [machine-readable observations](evidence/phase4-observations.json) for request outcomes, exact input and artifact digests, measured frontier coordinates, per-article KLD and PPL, and scheduling data. The companion evidence bundle contains reproduction commands, proposal and measurement records, queue checks, logs and Git checkpoints.

## Live reuse and verification

The warm pipeline restarted in 110.33 seconds using the persisted serial state. All 27 current benchmark files and all six final export sizes and modification times matched. The replay produced no new or changed quantization stage sidecars. The archived pre-migration benchmark file also persisted.

The Release suite passed 237 .NET tests, with the opt-in prepared-model smoke passing separately. The 37 Python tests and installation smoke of the actual tool package passed. Native fixture tests now interrupt or fail a quantizer or evaluator surrogate across the publication boundary and verify reacquisition, cleanup and repeated disposal. This qualification used one visible GPU. Multiple-root fallback was exercised in a unit fixture, and cross-process storage reservations remain local to each process.

A separate direct Q8-output, fixed-evaluator probe ran in overlap/control/control/overlap order. Serial median was 22.70 seconds (19.13–26.26) and overlap median was 16.19 seconds (13.54–18.84). All four 1,846,238,752-byte output hashes and evaluator KLD values matched. This warm-filesystem probe measured command overlap without application scheduling.
