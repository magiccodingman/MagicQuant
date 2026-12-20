# Original group candidates

## Question and control

Can preserving some source groups improve the measured size and fidelity frontier? Compare the same calibration, reference, evaluation route and discovery policy. Keep the old unspaced and curated frontier separately. A measured tie is a valid result. The [native preservation work](README.md) motivates this experiment.

The pre-export Qwen4 NVFP4 control has 1,295 tensors and 46,025,681,504 bytes. Its 20,480,458,756-byte N-gram component stays fixed. The retained Q8 carrier with all eight active groups set to BF16 matched source payloads within those groups, yet 371 other tensors differed. The whole carrier measured KLD 0.021817. An unchanged group contributes no incremental damage relative to its anchor. The carrier itself can still have measured damage.

## Implementation and reproduction

Use ordinary pipeline discovery. Record the source digest, tensor profile, imatrix, route and selected slots before and after isolation. Compare with an otherwise identical run with `--no-original-group-candidates`. Do not use a saved selection resume key for rediscovery. On Linux `discovery.reuse_compatible_gpu_plan: true` opts into the saved GPU plan compatibility check across small boot-dependent RAM changes. It still requires the matching non-RAM fingerprint and reconstruction of the stored evaluation policy hash. Actual admission uses live hardware.

* Group ID 203 (slot 204) means exact source names. ID 250 already identifies the model reference and could resolve to one global precision. ORG is never passed to the encoder as a type. The manifest carries original names for direct source preservation on clone. Cloning other weights does not transfer measured fidelity.
* The BF16 suppression threshold applies only to explicit precision overrides. The Qwen4 control used 30%. Compressed choices compete with each other under existing dominance and damage rules. No relative damage ratio is inferred from a zero denominator. ORG stays independent of the compressed anchor.
* Collapse equivalent precision choices before the Cartesian product. Check indexed carrier payloads when available. Distinct exact alternatives need matched isolation evidence. A derived universe change invalidates old decisions without changing the identity of compatible physical measurements.
* Compare general KLD and perplexity delta against the same native evaluation. Report full serialized bytes and decision bytes separately. Neither is measured VRAM. Keep hypothesis, predicted rank and measured results separate. No forced winner, export or model publication forms part of this test.

Run the OriginalGroupTests regression cases and the ordinary test suite. Operational timing and comparison belong in the campaign record after measurement.

## Amendment · 17 December 2026 · initial isolation

At the Qwen4 NVFP4 control, the carrier used 45,215,226,688 serialized bytes and 24,734,767,932 decision bytes after removing the fixed component. The configured BF16 suppression threshold was 30%. The separate continuation threshold defaulted to 4%. The initial IQ2_M probe banned seven groups and allowed only attention Q. This established an exclusion mechanism. It does not establish a missed winner.

Reconstruction from the retained 672 graph-backed one-group observations (84 per group) compared payload identity and length against the Q8 carrier. The table gives the union of changed source bytes across donors before quality filtering. Conditional bytes include protected experts and their changed companions. Saving maps count distinct group payload assignments that saved bytes while retaining every NVFP4 expert.

| Group | Old probe savings | Shared bytes | Conditional bytes | Saving maps |
|---|---:|---:|---:|---:|
| Embeddings | 3.23% | 1017118720 | 0 | 11 |
| Output head | 2.70% | 1017118720 | 0 | 4 |
| Attention Q | 4.06% | 1375731712 | 0 | 41 |
| Attention KV | 0.28% | 88080384 | 0 | 30 |
| Attention output | 0.59% | 184549376 | 0 | 23 |
| FFN up/gate | 0.57% | 1245708288 | 12079595520 | 21 |
| FFN down | 0.28% | 622854144 | 6039797760 | 21 |
| Router | 0% | 0 | 0 | 0 |

The TNG Q8_K_L preserved donor saved 562,298,880 FFN up/gate bytes and 252,641,280 FFN down bytes in separate isolations. Each retained all 120 NVFP4 expert payloads. Among 30 observed non-isolation learned hybrids, 13 preserved all experts and none of those 13 were curated. Unmeasured proposals cannot be inferred from measured rows.

The new initial probe issues zero group-wide savings bans. The 735 previously archival logical requests join the 105 continuation requests before pruning. This moves existing work without an additional sweep. Compare savings over the measured mutable group and over decision bytes. Exclude unchanged or padded choices. Keep the threshold at 4% for the group opportunity and retain hard damage, dominance, equivalent-truth and marginal trade rules. Where graph detail is absent, a positive measured size saving alone does not prove a group is unhelpful. Strictly fixed payloads are outside the local denominator. Competitive changes include their conditional region.

Reproduce with the same NVFP4 source, pinned imatrix and GPU route as the control. Compare the before/after slot logs, effective savings decisions, DuckDB prediction rows, candidate evaluation trace and measured manifest. Deduplicate by physical payload identity when counting native experts. No claim about the new measured frontier at startup.
