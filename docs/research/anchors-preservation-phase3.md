# Autonomous contextual discovery and production qualification

This campaign continues PR #20. The original main checkpoint is `2c9b18ad30ffdddfd0f3ee1faa62b1c6e47edd50`, Phase 1 is `9733e4c6ff46d613dbd309bfe568baba2954ac7d`, and Phase 2 is `e4cf3d079af7713eced737b3240cc4415cd21880`. The rollback bundle identifies all three. See the [Phase 1 record](anchors-preservation.md) and [Phase 2 record](anchors-preservation-phase2.md).

## Production carrier and candidate eligibility

The existing sampler builds carrier-local isolation snapshots through `TensorConfigGenerator`. `RankSafeKldPredictionService` and the DuckDB materializer consume those snapshots. Their coordinate system uses an exact-blanket size baseline and absolute native-reference KLD contributions. It differs from the Phase 2 research calculation that starts at the measured carrier and sums signed carrier-relative deltas. The latter remains research-only because changing that formula in production would also require matching feature and calibration changes in both prediction implementations and validating true candidate survival.

The explicit candidate ceiling separates the named carrier from the maximum family of additional recipes. Built-in ordering, per-role enablement, imatrix requirements, architecture filtering, and exact inherited carrier states carry forward. Derived combinations separate custom ceiling policies, while physical evaluation evidence keeps its existing construction and reference identities.

## Exact native mixed-precision anchor

Deferred behind a specific representation dependency. `TensorConfig.BaseQuant` stores one baseline ID, and group slots either inherit that baseline, store one learned recipe ID, or store an exact-scheme alias. `HybridQuant` decodes each native exact alias into a single scheme for the group. The size predictor requires `CreateExactBlanket` using the current native precision and resolves per-recipe learned maps from baseline IDs. Registering the packed artifact as a recipe would not give these paths an exact per-tensor retained state or distinguish decoding from exact original-tensor restoration. A source-scoped per-tensor inherited state with manifest identity would enable this cleanly. The prepared source is still the authoritative physical input and default reference. The packed exact-map lab explicitly checks 701 immutable payloads.

## Independent evaluation reference

Deferred from production. The current native pipeline uses the base artifact for source truth, pure native benchmark state, PPL comparators, and creation of reference logits, with shared baseline assumptions through pruning and prediction. Independent objectives need a separate reference-only state and a comparison contract that binds architecture, output dimensions, vocabulary identity, tokenization policy, corpus and numerical route. The prior qualification saw 30 whitespace token entries with different encodings between the official Gemma GGUF and the local conversion. This does not establish an incompatible token-index map for the matched corpus, but it precludes assuming general tokenizer equivalence from architecture identity. The separate research measurements continue to report official and BF16 fidelity without pooling their KLD values.

## Restricted two-axis proposal

An additive policy receives only the packed source and single-axis observations. The proposal stage rejects mixed outcomes. The byte estimate is the sum of measured singleton bytes minus source bytes. The predicted KLD uses the corresponding signed singleton differences against the packed reference. The 17 prior source and core singleton observations were supplemented by four measured IQ3_S and IQ2_S singletons. All four verified the 701 immutable payloads. The resulting eight cap proposals were frozen before scoring against withheld mixed observations. Across 78 measured mixed pairs, byte error was zero and KLD mean absolute error was 0.000253. Five cap proposals matched the known oracle winners. The other three were absent from the older measured oracle and were selected for targeted physical confirmation. This is a bounded lab selector, with a prior oracle used for scoring after proposals are frozen.

## Audit boundaries

Preservation builds check protected type, shape, SHA-256, companion scales and runtime options before publication. Exact-map paths reject conflicting overrides. Clone, export and cached outputs carry preservation evidence. Inventory-only reads cannot satisfy that evidence. A fully frozen source exits before numerical search. Physical benchmark reuse retains live route identity, and reference logits remain artifact and corpus scoped. Cross-route reuse is deferred pending proof of the successful route and fallback. Shared scratch cleanup checks per-process ownership, while aggregate process-wide reservations remain unsupported across processes. The optional single-root overlap behavior remains unchanged. Lower-anchor damage and variance decisions retain their established gates. Absolute KLD and signed changes remain separate.

The bounded carrier-local and oracle results do not justify a default secondary-context probe, wider rescue budget, or a global pruning relaxation. Keep independent runtime activation parity, external primary references, exact native anchors and broad multi-objective selection as explicitly tracked follow-ups.

### Implementation landmarks

| Contract | Implementation and evidence |
| --- | --- |
| Model and preservation scope | `MagicQuantModelId.GetRunModelIdAsync` includes the prepared artifact checksum and normalized freeze formats. `BenchmarkEvidenceService` includes the active preservation policy in recipe identity. |
| Protected construction | `QuantizationService.ApplyProtectedOverrides` enforces encoded type before dispatch. `EnsureProtectedOutputMatches` compares payload and runtime options. The packed integration tests cover forbidden mutations, exact clone, export, stale markers and certified reads. |
| Context and recipes | `BaselineQuants` and `RuntimeSearchSpace` retain a resolved named reference for inherited states. `CombinationDatabasePathService` separates the anchor and explicit family ceiling. |
| Absolute and signed metrics | `BenchmarkService` uses absolute reference KLD and rejects invalid candidate metrics. `analyze_anchor_panel.py` and `replay_packed_axes.py` retain signed differences in compatible observations. |
| Budget and cleanup | The late pipeline budget is per-run and accessed by serialized selection stages. Scratch stale cleanup checks PID and start-time identity. Cross-process capacity bookkeeping is outside the contract. |
| Output and compatibility | `HybridArtifactExportService` emits reconstruction maps and measured frontier evidence. Gemma shape fallbacks are witnessed through resolved maps, and tied embeddings use the text-only architecture profile. |

## Matched production result

The Q8_0 and Q4_K_M pipeline arms used fresh runtime and model databases, a common candidate ceiling of eight, the same enabled stock recipes, no imatrix, and an external cap of 64 physical quantizer or evaluator dispatches. Both used four 2048-token chunks per evaluator invocation. Candidate selection used General. Both produced identical native logits hashes in General, Code, and Math after different plan fingerprints. The full-corpus startup pilot was stopped before selection. Its evidence remains separate from the matched short runs.

| Carrier | Quantizer calls | Evaluator calls | Wall seconds | General observations | Curated hybrids |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 23 | 25 | 497 | 18 | 2 |
| Q4_K_M | 20 | 24 | 521 | 17 | 0 |

Neither run exhausted the cap or reported a failed native invocation. At the 850,000,000-byte cap, Q8 found KLD 0.024583 at 837,208,608 bytes and Q4 retained KLD 0.037787 at 806,058,528 bytes. At 915,000,000 bytes, Q8 found KLD 0.012237 at 914,035,488 bytes and Q4 retained the same stock point. The Q8 hybrid tensor payloads reproduced all 340 tensors of their Phase 1 counterparts. Each file had a 128-byte size increase from non-payload content. Q8 covered all eight distinct nondominated points in the observed union, while Q4 covered six. The region outside the observed union remains unknown.

Lower-carrier local predictions helped in controlled exact-map transfer in Phase 2. In this prospective production run, Q4 generated no interior candidate-validation requests and released no hybrid. The common configured recipe choices do not erase differences in learned samples, inherited assignment, filtering, and shortlist behavior. Both arms completed early, so the extra four physical calls used by Q8 were available to either arm under the budget. This supports retaining the established default and qualifying any new secondary-context mechanism against measured selection outcomes, not prediction error alone.

The three physically validated proposals all emitted their predicted byte counts and passed all 701 immutable payload checks.

| Embedding / head | Actual bytes | Development KLD |
| --- | ---: | ---: |
| IQ2_S / IQ3_S | 1,032,574,592 | 0.102102 |
| IQ3_S / Q4_K | 1,107,934,848 | 0.026050 |
| IQ3_S / Q5_K | 1,146,830,464 | 0.015987 |

The expanded development oracle includes 102 observed assignments, including the source and singleton states. The singleton policy recovered the best observed point at all eight byte ceilings. Across the 81 measured mixed predictions it had zero size error and KLD MAE 0.000293. The policy used 21 measured seed cells and proposed seven distinct previously unseen-by-the-selector mixed cells across eight ceilings. Three had no existing physical oracle measurement and were added in this phase. Nineteen nominal pairs remain outside the oracle. These findings qualify the restricted additive proposal method under this construction protocol. They leave an ordinary budget-matched Qwen pipeline comparison open.

## Practical qualification

Eight Gemma artifacts completed forty deterministic tasks each, with no process errors. Exact responses respected case for transformations and preserved JSON value types. Official Q4_0 scored 17/40, local Q4_0 and the Phase 2 841 MB hybrid 14/40, Q8 and the 914 MB hybrid 13/40, and BF16, Q4_K_M and the 837 MB hybrid 12/40. Reranking the Phase 2 reference KLD against these task scores gave 18 agreements out of 23 untied artifact pairs for the official reference and 6/23 for BF16. These are repeated comparisons of the same eight artifacts on five narrow task categories.

Seven Qwen artifacts completed the shared 24-task shortlist panel, also with zero process failures. No artifact exceeded 2/24 under strict short-answer and JSON scoring. Many responses added an explanation despite the requested output format. The exploratory last-number check credited 7/12 arithmetic and word-problem responses for the packed source and most finalists, and 6/12 for the Phase 1 survivor. The low output-format scores leave broad practical fidelity unqualified. The post hoc numeric check is a separate diagnostic. The archive retains the pre-correction scoring, the type-aware rescore, and every raw response.

## Independent text confirmation

The Phase 3 holdout uses complete lines from bytes 100054 through 139363 of the original held-out corpus. The Phase 2 fresh window starts at byte 202322. Exact stock duplicates across the two Gemma arms were evaluated once per reference after full-file digest comparison. Both Q8-discovered hybrids again improved both measured fidelities over stock automatic Q4.

| Gemma artifact | Bytes | BF16 KLD | Official Q4 KLD |
| --- | ---: | ---: | ---: |
| Stock Q4_K_M | 806,058,528 | 0.033229 | 0.203891 |
| Q8-discovered hybrid | 837,208,608 | 0.020744 | 0.188046 |
| Q8-discovered hybrid | 914,035,488 | 0.009978 | 0.171130 |
| Stock Q8_0 | 1,069,306,656 | 0.001698 | 0.152502 |

All three targeted Qwen proposals passed fresh eight-chunk evaluation and 701 untouched payload checks. Their KLD values were 0.095569 at 1,032,574,592 bytes, 0.028357 at 1,107,934,848 bytes, and 0.018965 at 1,146,830,464 bytes. The sub-1.05 GB point retains far more divergence than the higher-fidelity shortlisted artifacts.

The eight LFM3 exact maps were repeated on the new four-chunk panel. The pair increased BF16 KLD from 0.001911 to 0.005494 in Q8 while saving 274,268,160 bytes. In Q4_K_M it reduced KLD from 0.080687 to 0.053636 while adding 243,302,400 bytes. The direction confirmed the bounded conventional control. This experiment used matched exact maps and does not measure a separate LFM3 production search win.
