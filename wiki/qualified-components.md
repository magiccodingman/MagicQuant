# Independently qualified components and resource-aware discovery

Some model components warrant their own controlled comparison. Qwen4's Engram lookup table can account for many gigabytes of a download. Under the tested lazy-loading policy, llama.cpp mapped it on the host and allocated the same GPU weight buffer for two very different table sizes. Component qualification asks how much table storage can shrink within a strict fidelity envelope. Main-model discovery then compares the surrounding weights with that component held fixed.

**For a normal campaign**, [protect the exact source tensors](../docs/configuration.md#protect-a-source-component) and configure component accounting separately. The BF16 Qwen4 study kept the BF16 table. Preserving a source that already carries FP8 keeps that representation instead. The paired compression trials below describe a separate research workflow.

## Which number should I compare?

Take a hypothetical release with a 20 GB trunk, 1 GB of MTP and packaging, and a 40 GB Engram. The download is **61 GB**. The main size is **21 GB**. The fidelity benchmark scores the **20 GB** trunk. Cutting MTP in half could make deployment smaller without changing those scored weights. It tells you nothing about the quality of speculative decoding.

Use [trunk and main views](../docs/publication.md#browse-measured-alternatives) to examine both budgets. Check actual runtime allocations on your hardware.

## Keep the model identities separate

| Model or component | Role |
| --- | --- |
| Original authoritative BF16 model and Engram | The numerical source for construction and the overall fidelity reference. |
| Matched BF16 Engram control | A particular trunk with the authoritative BF16 table. Compare a table candidate to this artifact with all other bytes held fixed. |
| Selected qualified Engram payload | Exact encoded bytes held common across normalized baselines after confirmation. |
| Contextual discovery carriers | Distinct main-model compression settings for isolation and prediction. Each carries the same selected payload during normalized discovery. |
| Original external-derived reconstructions | Local rebuilds of a provider's original tensor assignments, including its original table type. These remain separate historical comparisons. |

Identify the component by source checkpoint, tensor name and shape, type, payload digest, and companion options. For Qwen4 the table is `per_layer_token_embd.weight` with shape 128 × 160,003,584. PLE projections and normalization have distinct roles and need their own placement and sensitivity evidence.

## Choose the component ownership policy

| Policy | How the encoded payload is chosen |
| --- | --- |
| Discoverable | MagicQuant may change the component while comparing eligible candidates. |
| Independently qualified and fixed | A separate matched panel selects an exact encoded payload. Subsequent normalized candidates reuse those bytes. |
| Authoritative immutable | The named tensors and companion values retain their original encoded bytes from the authoritative source. |

Use `source.freeze_tensor_names` to preserve the authoritative Engram tensor in Qwen4. This leaves other BF16 tensors eligible for compression. The source preservation policy has its own run identity. Local export manifests record the source GGUF and names needed for a verified reconstruction. Independently qualified components keep their own qualification receipt. [Configuration](../docs/configuration.md) · [Manifests and cloning](../docs/manifests-and-cloning.md).

Qwen4 development measured Engram sensitivity across three matched trunks. On the tested six-layer route, changing BF16 Engram to Q8_0 saved approximately 19.20 GB of encoded payload while leaving each trunk's GPU weight allocation unchanged. The aggressive trunk had a larger local KLD effect than the native and balanced trunks. Keep authoritative BF16 as the conservative working baseline while independent confirmation remains open. [Development measurements](../docs/research/evidence/qwen4-matched-retrospective-frontiers.json) · [Qualification record](../docs/research/qualified-components.md).

## Qualify before optimizing size

Build pairs with a byte-identical trunk. Match the rendered input, ordered token IDs, evaluated positions, chunk boundaries, evaluator version, and numerical execution route. Repeat the same-artifact control to estimate resolution. Before independent confirmation, specify the required contexts and domains, tail and mean fidelity limits, practical checks, and how to handle outliers. Keep the development observations separate from held-out results.

Choose the smallest actual payload that meets every required limit and any required deployment benefit. Set the manifest limit `requireDeploymentBenefitEvidence` when the policy requires a measured gain beyond download size. Each alternative then needs its own deployment evidence identity and a result against the frozen deployment criteria. Keep authoritative BF16 as the conservative control until the evidence supports a compressed representation. A byte saving never compensates for exceeding the fidelity envelope. Nominal format names do not prove monotonic quality.

## Name the reference with every comparison

1. **Absolute fidelity.** Measure KLD against the original authoritative BF16 model.
2. **Component-local fidelity.** Measure KLD directly against the identical trunk containing authoritative BF16 Engram. This isolates the table change in that context.
3. **Normalized main-model fidelity.** Compare trunk compression to a high-precision trunk carrying the selected exact Engram payload. Keep the original BF16 comparison alongside it.
4. **Contextual isolation and prediction.** Identify the measured carrier, changed tensor group, fixed payload, and exact evaluation. Use this evidence to predict or validate discovery trade-offs within its qualified scope.

A difference between two absolute KLD values does not establish direct component-local divergence. Record mean and tail KLD together. Report perplexity and practical behavior as separate observations, with their own controls.

## Preserve donor recipes before normalizing them

Extract original tensor assignments and preserve the provider attribution, source artifact identity, and original Engram type. A recipe family can describe the carrier even when the actual table uses another quantization. A component-only donor can suggest a table representation without entering the main discovery space.

Normalize the competing reconstructions around the same exact qualified table. Use authoritative original weights for mutable tensors and preserve source-immutable payloads. Keep normalized identities separate from original artifacts and their local reconstructions. An improvement from normalizing the table must not be attributed to main-model discovery.

Historical scores remain useful for understanding the original assignments. Reuse for a normalized candidate requires compatible physical construction, table payload, reference, corpus, and numerical execution. A nominal quantization label or matching tensor map alone does not identify an encoded artifact.

## Separate storage, optimization, and runtime memory

- **Total GGUF bytes** measure the download, including format overhead and every serialized component.
- **Engram bytes** measure the encoded table payload.
- **Other model bytes** measure the remaining payload. The current component-excluded serialized objective also includes header and alignment overhead.
- **Observed runtime memory** measures placement and allocations for a specified context, batch, backend, and offload route. Device weights, KV/state, compute buffers, mapped ranges, resident host pages, and storage reads are separate facts.

A fixed payload cancels out of absolute size differences. Percentage limits and relative resource budgets still need an explicit denominator. Physical GPU fit requires runtime evidence and depends on which of the remaining weights are actually offloaded.

## Decide whether historical measurements can be reused

| Historical record | Use in normalized discovery |
| --- | --- |
| Original donor tensor assignments and Engram type | Preserve as source evidence. Use eligible mutable assignments to construct a new normalized baseline. |
| Score from a carrier with a different Engram payload | Retain under its original identity. Rebenchmark the normalized carrier. |
| Score with the same component type but an unverified payload | Verify the actual payload and remaining physical construction before considering reuse. |
| Score with the exact payload and compatible construction | Reuse only within the verified reference, ordered evaluation, applied imatrix, and successful numerical route. |
| Compatible score originally used for a total-size frontier | Reuse the physical observation and recalculate resource figures and ranking under the new objective. |

## Revisit calibration when the selected payload changes

The pinned collector samples inputs to downstream matrix multiplication, including routed expert operations. It does not collect the lookup table's selected rows through Engram's row-read operation. Changing Engram can still perturb activations and routing that the imatrix records downstream.

Retain the original BF16 matrix as a reference and recovery artifact. If exact BF16 Engram and the calibration protocol remain the same, there is no component-driven reason to rebuild. For a different qualified payload, compare calibration stats from matched high-precision trunks with identical token streams and then test identical main-model quantization maps with the original and remeasured matrices. Use the same fixed table and held-out evaluation across the paired builds. Compare MoE visit counts and activation statistics by layer and expert, including low-coverage expert strata. Use the same authoritative trunk to collect both matrices. For both quantized builds, pin the component, mutable tensor type map and evaluator. Keep absolute fidelity against native BF16 and main-model fidelity against the high-precision normalized reference as separate comparisons. Set tolerances before evaluation. Retain the original matrix if the paired evidence supports retaining it. If recalibration gives a reproducible held-out advantage under the qualified representation, build the new production matrix with that representation and record its identity separately. [Calibration guidance](docs/Imatrix-Dataset.md).

## Preserve numerical authority in clones

A conventional clone transfers tensor assignments. A qualified clone additionally verifies the source checkpoint, exact selected payload, compatible tensor map, and companion options against a local carrier. This recovers the common component used in the normalized comparison. Rebuild from the authoritative source for all mutable tensors and verify the emitted artifact before benchmarking. A different checkpoint needs its own source-bound component qualification.

For the workflow and evidence boundaries, see the [configuration](../docs/configuration.md#bounded-qualified-candidate-rehearsal), [learning guide](docs/Learning-From-Existing-Quantizations.md), and [clone guide](../docs/manifests-and-cloning.md). The [Qwen4 research record](../docs/research/qualified-components.md) preserves measurements, controls, and outstanding gates.
