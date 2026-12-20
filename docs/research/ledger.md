# Research and implementation ledger

| Finding | Evidence and current status |
| --- | --- |
| Isolation can discard useful size/KLD choices | The original review reproduced the Qwen3.6-35B-A3B KV bad-trade decision. The isolated Q6 state saved 5,079,040 bytes and reduced KLD from 0.004491 to 0.004395. Absolute PPL ratio 5.55 triggered rejection. Scoped contextual rescue exists as an opt-in. Physical confirmation across incumbents remains open. |
| Context changes marginal damage | Phase 1 exact-map short-convolution tests found a favorable joint effect. The Phase 2 IQ4 oracle showed six discovery and four validation rank reversals. The inexpensive Q4 input restoration improved discovery and worsened validation. |
| Projection can conceal useful orderings | Phase 1 added raw/projected diagnostics and replay infrastructure. Phase 2 additive, greedy, and residual policies tied on frontier recall in the 27-map observed pool. Production benefit from more complex policies remains unverified. |
| Improved publication can come from existing measurements | Phase 2 reconstructed 48 strict size/KLD coordinates shared by the compatible Phase 1 arms. Better selections under 1.20 and 1.50 GB held up on seven of eight fresh articles each. Phase 2 added pre-spacing and elimination fields without changing selection behavior. |
| Aggressive regions can be unreachable | The Phase 2 staged Q8-carried population had no nonvirtual row below 1.20 GB. Lower built-in learning baselines lack the carrier role. Phase 2 added a warning when selected configuration requests those roles. Historical carrier-context safeguards appear in commits `8d3fed0` and `4c60321`. |
| Restoration can help within a cap | For LFM3, the 877.09 MB Q3 restoration reduced development validation KLD from 0.168390 to 0.152028. The 969.65 MB IQ4 embedding exchange worsened validation KLD. Qwen3.5-2B attention and FFN restoration helped on one short development partition. |
| Short screens can misrank close candidates | A one-chunk screen omitted the full winner at 1.00 GB and the runner-up at 1.10 GB under top-half promotion. Two chunks retained both in the observed panel. Confirm close candidates before adopting a hard gate. |
| Matrix size and recipe interact | All three shorter Phase 2 samples helped tested IQ4 on both development partitions. The full matrix led Q4 discovery and the 64-chunk variants led validation. Activation-vector stability and KLD rankings answer distinct questions. |
| Writer lifetime can serialize work | The storage refactor introduced model-scoped scratch leases in `4da733c`. Phase 2 warm overlap trials averaged 20.44 seconds serial and 12.34 seconds overlapped with matching output hashes and KLD. Matched production pipeline timing remains open at the Phase 2 checkpoint. |

## Historical questions

- Which exact weights, recipes, matrix and corpus accompanied the owner-reported 27B anomaly gains, and which records exist for the related model revision where the effect did not recur?
- Which earlier variance and damage thresholds were used for low-bit experiments, and which measured artifacts demonstrated the trade-off?
- Which historical scheduling experiments reported sustained gains across several artifact sizes and storage devices?

See the [hardware handoff](../discovery-handoff.md) and [published showcase](../../wiki/showcase.md) for the scope of prior evidence.

## Phase 3 additions

- The restoration workflow stages exact-map singles, independent confirmation and bounded pairs. It bypasses the need to calibrate the ordinary predictor on an incompatible carrier. [Command and evidence contract](../discovery-lab.md#stage-conditional-restoration).
- The scratch overlap experiment separates one writer from the lifecycle of up to two ordinary samples on one root. [Design and qualification boundary](scratch-overlap.md).
- Phase 2 staging counted 7,200 generated rows before anchor staging. Eight virtual rows were inserted and one generated row was marked virtual, leaving 7,199 nonvirtual plus nine virtual among 7,208 final rows. The terms refer to different stages. The Phase 3 cache check compares generated rows with the generator expectation and separately reports nonvirtual rows. A transient cache with the old table shape rebuilds once.

## Recovered documented 27B observations

The [Qwen3.8 27B regime-aware campaign](../../wiki/docs/Regime-Aware-Search.md) pins Dynamic v2 to `313447f257f7ebde0b968e4778feef774546ed81` and v3 to `4ca720788d1e01f1bff70c033e0d0028fd02e502`. The documented context campaigns recorded 12 confirmed beneficial rules, 95 harmful rules and 117 exact-context suppressions. The report describes an attention-output patch that helped a Q4 blanket and hurt an IQ3 blanket, and a feed-forward-down patch that became a strict win in the IQ3 context. An embeddings rank flip measured only 0.000031 KLD and was treated as suppression evidence.

Composition probes did not justify a generic synergy gain. A context-derived point at 16.241945 GiB and 0.011087 KLD added a nondominated option near the 16.414560 GiB and 0.007412 KLD release point. These are documented model-specific observations. The exact native weights and measurements for the separate owner-reported larger anomaly case still need identification.

## Phase 4 additions

- Optional autonomous donor restoration uses a measured low-bit interval and full benchmark requests. The scope is one interval and capped singles and pairs. Stock reconstruction is checked before any swap is attributed to the stock recipe.
- Live evidence fingerprints retain numerical routing and exclude raw hardware-probe durations. A crossover derived from timing remains part of identity because it changes dispatch.
- A production LFM3 IQ3_S embeddings-plus-KV candidate saved 24,076,288 bytes and reduced General KLD by 0.032029. It beat the byte-identical stock rebuild on all four fresh articles. A second pair achieved the best KLD under 900 MB. Phase 4 repeated the scheduling benefit with matching artifacts, quality and stable evidence identities.
- The Phase 3 rollback checkpoint is `e1de353039e0cfa1d85b37574547ff3bd551c596`. Results and open qualification questions are tracked in the [Phase 4 campaign](phase4.md).

## Phase 5 release qualification

The fifth phase qualified 36 unique LFM3 artifacts on one frozen three-domain protocol and retained older evaluation panels as historical results. Prospective low-bit structural proposals produced an intermediate 924 MB Q3 point and 965 MB IQ4 point. The matched calibration pilot found smaller but positive General gains on fresh data, with a Code regression on one recipe. Raw external and rebuilt donor artifacts remain separate comparators. See [Phase 5](phase5.md) for hard-cap winners, domain conditions and practical results, and [the pre-merge audit](phase5-audit.md) for dispositions and boundaries.

## Configurable discovery anchors and source preservation

See the [follow-up campaign](anchors-preservation.md) for the independent anchor and preservation controls, the packed Qwen payload verification, and the gated Gemma QAT inputs.

## Anchor science and preservation optimization, phase 2

The [campaign record](anchors-preservation-phase2.md) preserves the Phase 1 and main checkpoints, documents certified packed-output enforcement, and records the two-tensor Qwen oracle and the matched Gemma transfer panel.

The two-matrix packed oracle measured 95 unique cells with all 588 protected payloads intact. Fine-grained context mattered in both directions: carrier-local Gemma learning improved lower-carrier prediction on both references, and official versus native fidelity selected different Q4_0 unions. The conventional LFM3 carrier panel also reversed both singleton directions. See the [compact Phase 2 observations](evidence/anchor-preservation-phase2-observations.json) for comparable measurements and corpus identities.

## PR #20 Phase 3 production qualification

The [Phase 3 record](anchors-preservation-phase3.md) separates the discovery carrier from ordinary candidate eligibility and documents the restricted packed replay and mixed-source representation dependency.

## PR #20 Phase 4

The [campaign record](anchors-preservation-phase4.md) traces ten persisted Gemma predictions to five effective layouts, measures rejected maps, and qualifies an experimental bounded confirmation path.

## PR #20 Phase 4.1 reference and budget closure

See the [qualification record](anchors-preservation-closure.md) before interpreting any original official-Gemma reference claim. Historical raw-index diagnostics remain available. Independent semantic objective comparisons are unqualified. The qualified scope includes masked preservation, explicit carrier and ceiling policy, and capped experimental near-miss confirmation.
