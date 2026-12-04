# Independent component qualification and resource-aware discovery

## Status

Development and measurement preparation. See the [mechanism audit](qualified-components-audit.md), [Qwen4 preliminary evidence](qwen4-preliminary.md), and [campaign reassessment](qwen4-resource-reassessment.md). The existing campaign remains at 898 of 2,936 calibration chunks. No canonical campaign matrix, discovery rows, survivors, export, or release-ready configuration follows from this work.

## Scientific protocol

Use authoritative BF16 Engram as the control. In a matched pair, keep the surrounding trunk byte-identical and log the render, tokenizer, ordered position and route identities. Compare the compressed candidate directly to the matched BF16 control for local KLD. Compare both against the native model for absolute KLD and report signed differences separately. The first balanced Q4 panel uses one existing pilot chunk and is development evidence only. It can reveal a measurable discrepancy and exercise the controls. It cannot establish a noise floor across domains or qualify a released representation.

Confirm repeatability and coverage with independent repetitions and block-level paired evidence before freezing strict numerical limits. The confirmatory panel must specify context and domain cells in advance. A candidate passes only when every required cell supplies compatible evidence, bounded local and tail KLD, bounded absolute KLD and perplexity increases, and practical qualification. Select the smallest passing actual payload. No storage improvement can compensate for missing or failed confirmation. Limits in unit tests are synthetic and are not publication thresholds.

The tested table is the sole tensor selected, per_layer_token_embd.weight. Its authoritative shape is 128 × 160,003,584, with 20,480,458,752 elements and 40,960,917,504 BF16 bytes. Q8_0 cells are 32 values per 34-byte block. Groups containing PLE helpers remain separate. Ordinary Q6_K is not directly supported at this row width.

## Safety and experimental requests

| Request | Budget and activation | Disposition |
| --- | --- | --- |
| Native quantizer BF16 override on stock Q4 trunk | One CPU attempt within a 29 GiB cgroup, with an admitted sequential challenger only after success | Watchdog saw sustained memory stalls and swap activity during the BF16 table. The timeout wrapper had moved the native process outside the supervised process group, so the remaining scoped quantizer was identified and killed. Partial output was removed after exit. No scoring ran. |
| Bounded streaming fixture | Existing pinned GGUF metadata and C reference quantizer, two formats on a small local fixture | Both emitted types, offsets and payload lengths validated. |
| Production exact-map Gemma wiring fixture | One CPU-only physical build with existing local authoritative and donor files, 6 GiB RAM ceiling and zero scope swap | The test uses synthetic confirmation observations to exercise wiring. The real Gemma exact-map test passed in 1 minute 18 seconds after a compile-only namespace fix. |
| Qwen4 streaming continuation | Two fixed-trunk outputs at up to 48 MiB/s with 8 MiB source blocks and writeback every 64 MiB, at most 45 minutes each, no full campaign | Each output hashes streamed tensors and verifies the emitted layout. Evaluation is conditional on matched non-component hashes and BF16 control identity. Limit to five one-chunk invocations on the non-display GPU with 12 offloaded layers and lazy placement. |

The streaming script is a research fixture, not a supported conversion or deployment tool. It uses a local pinned GGUF writer and the pinned ggml C reference Q8_0 kernel. On a successful panel, the native check hashes the same BF16 table in both constructions. Header and payload accounting must be reconciled independently from the measured GPU allocation. Paired payload evidence covers all trunk tensors from one physical Q4 parent and does not justify a Q4-conventional regression on its own.

## Retrospective resource-axis replay

Reconstructed encoded payload sizes for all 912 tensors in seven stock quantizer dry-runs at llama.cpp 59b7165. Sizes use the actual planned encoded type and its block geometry. Reconciled each total to the quantizer's rounded MiB report. These figures exclude the GGUF header and padding. They are not measured runtime memory.

| Recipe | Varying Engram payload (bytes) | Fixed BF16 total payload (bytes) | Payload excluding Engram (bytes) |
| --- | ---: | ---: | ---: |
| IQ2_M | 23,625,553,408 | 53,066,212,864 | 12,105,295,360 |
| IQ3_S | 27,350,758,400 | 56,791,417,856 | 15,830,500,352 |
| Q3_K_M | 28,916,231,424 | 58,356,890,880 | 17,395,973,376 |
| Q4_K_M | 36,067,185,408 | 62,947,787,520 | 21,986,870,016 |
| Q5_K_M | 41,008,009,984 | 66,608,583,424 | 25,647,665,920 |
| Q6_K | 51,297,748,992 | 70,498,179,072 | 29,537,261,568 |
| Q8_0 | 59,982,224,896 | 79,182,654,976 | 38,221,737,472 |

All three axes preserve the same seven-recipe order in this replay. This is a negative finding for baseline reordering, limited to the tested stock plans. With fixed BF16, Q5_K_M to Q4_K_M reduces the payload by 3,660,795,904 bytes on either axis, or 5.50% of total fixed payload and 14.27% of the non-Engram payload. A 10% saving gate would differ. A univariate affine interpolation fraction is invariant to subtracting a constant from both endpoints and the query. Conditional gates using relative growth, percentages or independently defined absolute ceilings can differ. No measured KLD frontier, prediction gain, or realized discovery improvement follows from this replay.

## Product contracts in this checkpoint

- A component qualification receipt carries the authoritative checkpoint, quantizer and evaluation scope digests, the frozen acceptance policy, measured alternatives, and selected exact payload identity.
- Component-only donor eligibility can yield a component proposal without yielding an eligible carrier. Normalized recipe identity binds the original donor and exact selected payload. The original learned recipe remains intact.
- The exact-map construction path can stage a qualified artifact from the original native source, reject immutable overlap and fallback, insert the qualified bytes, and re-read the output before returning its measured serialized footprint.
- Benchmark and probe commands can request a lazy policy on compatible llama.cpp versions. The request scopes plan caches and numerical evidence. Calibration remains separate, and actual runtime logs still determine observed placement.
- Existing discovery, host hardware admission, ordinary export, public model-card generation and clone workflows still need component-aware integration. No configuration enables the unfinished workflow.
- Physical evidence remains keyed by construction and actual numerical route. A different footprint objective should invalidate derived decisions independently. A fixed payload cancels in absolute deltas, while percentage thresholds and size ceilings still need the selected denominator.

Retain the partial calibration without restarting it. Full campaign admissions remain absent. A later run can reuse calibration after verification of the authoritative GGUF, corpus, grouping and segmented accumulation protocol. Existing stock and native artifacts remain controls, with their original metadata and objective labels.

## Remaining gates

Independent development and confirmation, practical checks, placement and aggregate host/accelerator admission, per-artifact objective propagation, external donor learning in the ordinary workflow, end-to-end bounded rehearsal, generated component model cards, clone and restart qualification, and a validated publication profile remain open. The current state warrants a draft and further bounded qualification.
