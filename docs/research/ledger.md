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
