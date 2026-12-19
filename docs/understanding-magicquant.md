# Understanding MagicQuant

[Save your shortlist before building](publication.md). Imagine liking five recipes but having room for two files. Build those two, keep the other three as recipes, and return later. A link to a provider points to their file. MagicQuant measured its own reconstruction.

[Back to the project README](../README.md) · [Application guides](index.md) · [Technical and research wiki](../wiki/index.md)

MagicQuant helps you find useful GGUF quantizations for a specific model. It is built for people who want to make better use of storage and inference hardware, rather than choose a quantization by its name alone.

You do not need to understand the mathematics of prediction or KL divergence to get started. This guide explains the idea, what you get, and when to use the different workflows.

## Why a quantization label isn't the whole story

A model contains many tensors: arrays of weights used for different jobs. Embeddings represent tokens, attention helps the model use context, and feed-forward layers transform information. Some models also contain experts, convolutional layers or other architecture-specific components.

Quantization stores those weights using fewer bits. This can substantially reduce file size, but it also changes the numbers the model uses. Different tensors may react very differently to that change.

A name such as Q4_K_M is a recipe, not a promise that every tensor is stored at four bits. A good recipe can already mix representations, retaining more precision where it matters. Different recipes make different choices.

MagicQuant asks a practical question: **can we combine useful choices from these recipes to get a better measured model at a useful size?**

## What is different about MagicQuant?

Imagine two compatible recipes. One retains more precision in attention; the other spends more precision on feed-forward weights. MagicQuant can test how those choices behave on your model, then investigate promising combinations.

| Illustrative group | Recipe A | Recipe B | Possible hybrid |
| --- | --- | --- | --- |
| Attention | Q6 | Q4 | Q6 |
| Feed-forward | Q4 | Q6 | Q6 |
| Embeddings | Q8 | Q5 | Q5 |

These are simplified examples of assignments, not measured results. Actual recipes specify individual tensor types and may contain architecture-required exceptions. More precision is not automatically a better trade, and a change that helps one group in one context may hurt in another.

Rather than guess or build every combination, MagicQuant:

1. Learns actual tensor assignments from compatible quantizations.
2. Measures the effect of isolated group changes in a discovery context.
3. Predicts which combinations deserve a real benchmark.
4. Constructs candidates (or evaluates verified graph recipes), measures their sizes and fidelity, and selects useful results.
5. Exports GGUFs and the evidence and recipes needed to understand or reproduce them.

The search can also use bounded context, anomaly, rescue and restoration mechanisms where configured and supported. The [technical wiki](../wiki/index.md) explains why they exist and where their assumptions can fail.

## What makes a measured result useful?

MagicQuant considers both actual file size and measured divergence from a reference model.

- **A direct win:** a candidate has lower divergence at the same or smaller size.
- **A better intermediate trade:** a candidate provides more fidelity for its additional bytes than the straight-line comparison between neighboring measured choices.
- **A useful size option:** a candidate fits a deployment budget that another candidate cannot satisfy.

For example, the historical 4B campaign recorded:

| Choice | Size (GB) | KLD (lower is closer) |
| --- | ---: | ---: |
| UD-Q5_K_XL recipe | 2.73 | 0.009839 |
| **MQ-Q5_K_1 hybrid** | **2.88** | **0.006632** |
| LM-Q6_K baseline | 3.08 | 0.004640 |

The hybrid reduced measured divergence by about 32.6% for about 5.5% additional storage versus the smaller external-derived recipe. It also beat the interpolated size/fidelity line by about 12.9%. The numbers use rounded table values. The external recipe was reconstructed locally; this is not a benchmark of the provider's original upload. [Full worked example](../wiki/overview.md#example) · [Selection methodology](../wiki/docs/Nonlinear-Winners-And-Survivors.md).

There is no obligation for a MagicQuant hybrid to win. A stock recipe may be the best choice at your budget. The [published showcase](../wiki/showcase.md) and [LFM3 research](research/phase5.md) give concrete examples of these trade-offs.

## Choose the workflow that fits your starting point

| Starting point | Suggested workflow |
| --- | --- |
| Compatible high-precision model weights | Full discovery pipeline |
| Compatible fine-tune and a published MagicQuant manifest | Clone the recipes, then examine fresh local benchmarks |
| Supported prepared GGUF with important encoded tensors | Protect selected source formats and search around them |
| Existing measurements and predicted candidates | Prediction validation and research diagnostics |

Start with [setup](setup.md), [commands](commands.md) and [configuration](configuration.md). For cloning and publishing, follow the [manifest guide](manifests-and-cloning.md).

### Learn from other quantizations without copying their weights

MagicQuant can learn the tensor assignments of compatible external GGUFs, for example Unsloth's. It normally rebuilds those recipes from your own source weights for controlled comparisons. A recipe is not a set of trained weights, and it does not automatically reproduce a provider's calibration or extra transformations.

When publishing the same model, the recommended default is to link to the original external provider's surviving baselines rather than re-host them. For variants the provider does not host, cloning or local export may be appropriate. See [best practices](best-practices.md#link-upstream-for-the-same-model-build-locally-for-variants).

### Protect the parts you do not want changed

An already optimized model may contain packed weights whose exact numerical representation is valuable. In supported prepared-GGUF workflows, you can freeze specified original formats. MagicQuant uses a source-resolved mask, preserves the selected payloads exactly and verifies them after construction.

Think of a group containing two Q4_0 tensors and two Q8_0 tensors. If the original Q4_0 tensors are protected, a compatible Q6 group proposal can still change the two eligible Q8_0 tensors. It cannot overwrite the original protected tensors. A newly assigned Q4_0 tensor is not automatically added to the original freeze mask.

This is especially useful when working around already packed weights. A controlled Qwen3-1.7B NVFP4 research campaign reduced the 2.044 GB packed file to 1.229 GB while preserving 701 untouched payloads. [Research evidence](research/anchors-preservation-phase2.md).

Encoded preservation does not itself guarantee identical model behavior: the surrounding eligible tensors can change the outputs. It also does not establish activation or kernel parity across different inference runtimes.

### Choose where discovery learns

The discovery anchor is the carrier used for isolation learning. The default is Q8_0, but you can explicitly select a compatible built-in recipe or bit family. A separate candidate family ceiling allows you to change which ordinary recipe families participate without necessarily changing the anchor.

For example, you may want to learn in a Q4_K_M context while permitting configured Q6 recipes as candidates. These settings are independent of freezing. They also do not change the production evaluation reference, which remains the native source.

A lower anchor is not inherently better. Controlled experiments found much lower prediction error in some local four-bit contexts, but the matched Gemma production campaign still found better hybrids using Q8. [Research and limits](research/anchors-preservation-closure.md). See [the exact configuration options](configuration.md#discovery-anchor-and-prepared-gguf-source).

## What the measurements mean

**KLD (KL divergence)** measures the difference between reference and candidate output probability distributions on evaluated tokens. Lower is closer to the chosen reference; zero means the compared distributions agree under the measurement protocol. This is useful for finding subtle differences beyond checking whether the next generated word matches.

**Perplexity (PPL)** summarizes how much probability the model assigns to the observed tokens. It is another useful signal, but similar perplexity does not guarantee similar model behavior.

**File size** is the actual size of the GGUF, not a nominal bit label. It is not the same as total inference memory: context, KV cache, runtime buffers, offloading and separate components can matter.

None of these alone establishes practical task accuracy. Evaluate important workloads separately before deployment. Scores from different references or incompatible token/evaluator conditions should not be ranked together. The [measurement evidence guide](measurement-evidence.md) and [reference integrity audit](research/anchors-preservation-closure.md) describe the deeper requirements.

## What you receive

A discovery campaign produces a curated set of useful quantization options rather than a single universal winner. Depending on the run, outputs include GGUFs, a model card, measured results, exact tensor configurations and replacement explanations. Manifests let other users rebuild compatible recipes and benchmark them on their own weights.

Discovery is an offline research/build workload, not a requirement for ordinary inference. It can take substantial compute and temporary storage. MagicQuant measures hardware scheduling options and reuses compatible evidence; use dedicated scratch space and plan for repeated writes. [Storage](storage.md) · [Hardware best practices](best-practices.md).

## Why rebuild the same weights for every experiment?

Think of testing one changed tensor in a large model. The surrounding weights may already exist with exactly the right encodings. On eligible routes, tensor graphing allows MagicQuant to keep these payloads and compose candidate recipes from them instead of quantizing and writing an entire model again. A qualified selected loader can score the resulting candidate without a temporary standalone GGUF; otherwise MagicQuant can build a verified standalone or use the conventional path.

This changes how experiments are prepared, not how the prediction engine judges them. The final models are ordinary GGUFs. [Learn the concept with worked examples and real campaign measurements](../wiki/docs/Tensor-Graphing.md).

## Why a smaller download may fit the same GPU

A Qwen4 file contains a large Engram lookup table. With the tested lazy-loading runtime, that table is mapped on the host, and selected rows are read during inference. Shrinking it changes the download size while the GPU can still load the same model weights. Host memory, disk behavior, and runtime GPU memory each answer separate deployment questions.

MagicQuant's component workflow asks how much this table can shrink while keeping its behavior close to BF16. It uses matching model pairs so the table is the only change. Once a representation qualifies, all competing recipes use the exact same table. That makes comparisons about the surrounding weights fair, including comparisons with locally rebuilt recipes learned from an external provider. The original BF16 model stays available as the overall quality reference. A second comparison against the same surrounding weights with the original table shows how much the table itself changes the model. Both comparisons matter because a table change can interact with compression elsewhere. If the evidence favors keeping the original table, MagicQuant can protect it by name while continuing to explore the surrounding weights. [Methods and current evidence](../wiki/qualified-components.md).

## What's supported versus what's being researched?

| Capability | Current status on main |
| --- | --- |
| Recipe learning, group-level discovery, measured selection and manifest cloning | Supported workflows |
| Prepared GGUF input, exact format freezing, built-in discovery anchors and independent candidate-family ceiling | Supported opt-ins, subject to toolchain and model compatibility |
| Tensor graphing, exact encoder reuse and selected loading | Qualified opt-ins with construction and evaluation admission gates; see [tensor graphing](../wiki/docs/Tensor-Graphing.md) |
| One-shot interior near-miss confirmation and adaptive restoration | Optional bounded mechanisms; see configuration and research qualification |
| Independent prepared-reference scoring | Isolated research command with strict compatibility, not the pipeline optimization objective |
| Restricted-space prediction, secondary-context learning and automatic outlier repetition | Research or future qualification |
| Arbitrary native-map anchors, independently selected primary pipeline reference and mixed-source tensor ownership | Future architecture; not supported production options |

See [the current configuration guide](configuration.md) for exact syntax. See [the campaign ledger](research/README.md) for detailed dispositions, negative results and open questions. Check the installed version before using newer main-branch features.

## Where to go next

- [Install and configure](setup.md) — run your first campaign.
- [Publish or clone recipes](manifests-and-cloning.md) — reuse the work.
- [Browse measured models](../wiki/showcase.md) — see what discovery can produce.
- [Learn the science](../wiki/index.md) — prediction, nonlinear winners, search and reproducibility.
- [Read the original campaign records](research/README.md) — exact protocols, evidence, and unresolved questions.

## Why the original model stays out of the export list

MagicQuant uses your original model to compare quality and size, whatever its weight format. It stays available for discovery and README comparisons. Only candidate models compete for space in the final selection. The original takes no slot and is never queued for automatic export. An older saved run can therefore show different finalists when MagicQuant reapplies spacing to its recorded results.
