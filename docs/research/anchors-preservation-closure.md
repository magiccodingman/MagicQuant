# PR #20 Phase 4.1 qualification

The closure starts from Phase 4 checkpoint `7c7b0a010067b51870848882a089b07c7fea928b`. The five rollback refs include original main and each Phase 1–4 completion. All earlier PDF and checksum evidence remains unchanged.

## Gemma historical measurement disposition

The Phase 1 paired shell commands and Phase 2–3 transfer tools use the pinned llama.cpp evaluator with `--kl-divergence-base` and `--kl-divergence`. Reference generation tokenizes text and serializes context, vocabulary width, chunk count, ordered token IDs and packed log probabilities. Comparison reads those token IDs directly. It does not retokenize the supplied text for the candidate. Both generation and comparison apply the model's BOS rule at each chunk start. For these SPM artifacts the effective rule is to insert BOS 2 and avoid EOS. The scored positions run from half-context through the penultimate position in each chunk, with the next token as the observed target. The evaluator compares logits by numeric output index and checks vocabulary width. It does not align or validate token meanings.

The indexed vocabulary audit found 262,144 entries in each file. Exactly 30 ordered piece strings and their recorded token types differ, at IDs 138–167, where the local conversion stores repeated spaces and the official export uses repeated SentencePiece whitespace markers. The audited official headers each contain one disputed input ID and no disputed next-token target. The latter fact does not remove those 30 output coordinates from a KLD summation. The native and official headers used different token streams in all four recovered panels. Their differing positions are 4,068 of 4,096 for Phase 1 and 2,028, 2,001 and 2,022 of 2,048 for Phase 2 development, Phase 2 confirmation and Phase 3 confirmation respectively.

| Evidence | Disposition |
| --- | --- |
| Native BF16 and compatible local-Q4 comparisons | Qualified under their recorded artifact, reference, corpus and route |
| Historical official-file scores | Raw-index diagnostics conditional on the official serialized token stream |
| Official-dependent semantic rankings, dual-objective frontiers and transfer accuracy | Unqualified as semantic or common-position comparisons |
| Historical agreement of official KLD with task ordering | Descriptive agreement with the historical raw-index metric only |
| Practical chat task outcomes | Retained under each recorded artifact, template and scorer |
| Production Gemma selection, packed Qwen, and conventional LFM3 | Unaffected by the official-reference incompatibility |

Safe semantic requalification would need a verified correspondence for differences in the entire output distribution, a frozen common token stream and identical effective BOS behavior. The current equality checker correctly refuses the original official file. No normalized file was produced. A small compatible local-Q4 replay independently verifies the supported reference-only path. This distinction is recorded alongside the original research to keep raw outcomes available.

## Code and policy audit

- Preservation selectors come from the authoritative source inventory. The output reader uses those exact protected names. Authoritative membership does not expand when a candidate assigns an eligible tensor a protected format. Inventory lacks payload hashes and cannot pass certified output verification.
- Ordinary construction, isolation, learned swaps, near-miss confirmation, rescue and restoration use the same protected override and output-proof path. Exact maps and clone reject conflicting protected types. Export rebuilds under explicit source/preservation settings. Certified reads compare type, shape, length, payload SHA-256, companion scales and recognized per-tensor options. The deterministic fixture now covers Q4_0 protection in the same semantic group as eligible F16 and other packed types. Size estimation aggregates physical isolation deltas, measured bytes govern release decisions, and unmeasured mixed-format deltas remain estimates.
- Automatic family ordering and explicit built-ins share the existing resolver. The optional ceiling applies to ordinary recipes in each role. The selected carrier is retained as the documented inherited-state exception. Compatibility and role policies still constrain donors and fallback. The derived store separates carrier and ceiling. Exact manifests and concrete construction identity govern safe deduplication, never nominal size alone.
- Benchmark evidence keeps the source, preservation policy, recipe, evaluator, corpus, reference and execution policy distinct. Live numerical policy is checked before cross-context measurement reuse. An equal archived logits digest alone does not authorize skipping live route checks. Artifact ownership checks PID and process creation time for ordinary and overlapping leases. Shared capacity coordination across concurrent processes remains unsupported. Single-root overlap and cancellation behavior retain their tested scope.
- A confirmed gap let the experimental interior near miss dispatch despite an exhausted shared conditional budget. It now acquires capacity through the same serial run budget as rescue and restoration. Compatible evidence can be consumed at zero cap without launching batch construction. The existing measured line, byte windows and near-anchor protections still apply. With zero tolerance there is no additional lookup or dispatch. The Phase 4 production finding remains applicable to its recorded uncapped configuration.
- The isolated scoring command now archives an explicit failure receipt for a zero-exit invocation that omits required metrics. Its artifact, corpus, evaluator and token-sequence evidence stays separate from construction, release and learned donor state.

## Feature disposition and next initiative

| Capability | Disposition |
| --- | --- |
| Exact preservation, configurable built-ins, independent candidate ceiling | Production opt-in |
| Inventory-only planning and preserved-artifact proof | Qualified performance and correctness |
| One-shot interior near miss | Experimental opt-in with shared cap |
| Independent reference scoring | Isolated research command with strict compatibility |
| Restricted singleton selection, signed/pooled prediction, secondary context, stability repeats | Research tooling and future qualification |
| Independent primary optimization objective, native exact source inheritance and restoration | Next-initiative architecture |
| Fixed multi-source tensor ownership and exact payload transplantation | FrankenQuant roadmap only |

The next initiative can build on source-resolved freeze masks, protected encoded proofs, separate construction and evaluation identity and explicit role boundaries. It still requires per-tensor source ownership and exact original-payload restoration, projector compatibility, calibrated practical deployment qualification and comparison against a simpler single-source QAD workflow. The owner-provided LFM3-VL-2B QAD artifact remains a future example. A trustworthy sub-1 GB LFM3 target motivates that research. No broader model campaign or FrankenQuant implementation was started in this closure.
