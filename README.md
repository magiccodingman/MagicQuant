# MagicQuant

![MagicQuant](https://raw.githubusercontent.com/magiccodingman/MagicQuant/main/assets/icon.png)

[![NuGet version](https://img.shields.io/nuget/v/MagicQuant.svg)](https://www.nuget.org/packages/MagicQuant/)
[![NuGet downloads](https://img.shields.io/nuget/dt/MagicQuant.svg)](https://www.nuget.org/packages/MagicQuant/)
[![Build and tests](https://github.com/magiccodingman/MagicQuant/actions/workflows/dotnet.yml/badge.svg)](https://github.com/magiccodingman/MagicQuant/actions/workflows/dotnet.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://github.com/magiccodingman/MagicQuant/blob/main/LICENSE)

**Fit more model into your hardware. Keep more of what makes it useful.**

MagicQuant is an open-source **mixed-precision GGUF discovery engine for llama.cpp**. Give it a model and a question. **If I have room for one more gigabyte, where should I spend it?**

Two recipes can fit the same machine and make very different predictions. MagicQuant learns how llama.cpp and other publishers distribute precision, measures which groups of weights are sensitive, and tries new combinations. You get a range of measured choices, credit for the recipes they came from, and the files needed to reproduce them.

- **Find a better trade.** In a [4B comparison](docs/understanding-magicquant.md#what-makes-a-measured-result-useful), 5.5% more storage bought 32.6% lower divergence from the reference.
- **Keep carefully optimized weights intact.** A [packed NVFP4 experiment](#research-compress-around-protected-weights) saved about 40% while retaining every protected payload.
- **Test a new combination without writing another model.** A [Qwen4 study](docs/research/mqe044.md) measured 13 combinations in 1,000.2 seconds of scoring using existing tensor encodings. It needed **zero new encodings and zero standalone GGUF builds** for those tests.

[Download models on Hugging Face](https://huggingface.co/collections/magiccodingman/magic-quant) · [See measured results](#measured-results) · [Install MagicQuant](#install-and-run) · [Read the plain-English guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/understanding-magicquant.md) · [Explore the research](https://github.com/magiccodingman/MagicQuant/blob/main/wiki/index.md)

## Why MagicQuant?

A model is not equally sensitive to compression everywhere. Two GGUFs with a similar size can behave very differently depending on which tensors retain precision. Why settle for a single named recipe when a better combination might exist?

| What you want | What MagicQuant does |
| --- | --- |
| More fidelity at a similar size | Discovers hybrids by combining measured strengths of compatible tensor recipes. |
| Fit a tighter storage budget | Compares projected GGUF sizes and measured fidelity before export. |
| Make use of expert quantizations | Learns actual tensor assignments from llama.cpp and compatible external GGUFs, including Unsloth recipes. |
| Preserve a carefully optimized representation | Opt in to exact tensor freezing for supported prepared GGUFs, while still optimizing eligible tensors in partially frozen groups. |
| Target an aggressive compression region | Choose a discovery anchor and independently configure the maximum ordinary candidate bit family. |
| Quantize a related fine-tune | Clone a published tensor recipe set onto compatible source weights and benchmark the results locally. |
| Avoid rebuilding the same weights for every experiment | [Tensor graphing](wiki/docs/Tensor-Graphing.md) reuses exact encodings and can evaluate eligible recipes without a temporary full GGUF. |
| Understand and reproduce the result | Export model cards, measured outcomes, exact maps and manifests; reuse compatible measurement evidence. |

MagicQuant is not another inference runtime or a guarantee that every model can be made smaller without a loss of capability. It is a tool for **discovering, measuring and sharing better numerical trade-offs** on the models and toolchains it supports.

## Measured results

### Published models: discover more choices

The [Qwen3.6-35B-A3B release](https://huggingface.co/magiccodingman/Qwen3.6-35B-A3B-MagicQuant-GGUF) contains eight MagicQuant hybrids and two baseline recipes. Selected measured options:

| Recipe | File size (GB) | KLD ↓ |
| --- | ---: | ---: |
| llama.cpp Q8_0 | 36.90 | 0.004654 |
| **MQ-Q6_K_1** | **31.59** | **0.005149** |
| **MQ-Q5_K_1** | **29.19** | **0.005523** |
| **MQ-Q4_K_M_1** | **24.82** | **0.007799** |
| **MQ-IQ3_M_1** | **17.60** | **0.026330** |
| Unsloth-derived IQ3_S | 13.68 | 0.068376 |

The 29.19 GB hybrid is about **21% smaller than the Q8 baseline** on this campaign, with a measured increase in divergence. The full release includes choices down to 9.59 GB. [Complete measured table and pinned evidence](https://github.com/magiccodingman/MagicQuant/blob/main/wiki/showcase.md#discovery-a-35b-moe-release).

### Research: compress around protected weights

In a controlled Qwen3-1.7B NVFP4 campaign, MagicQuant's exact-map research preserved all 701 untouched tensor payloads, including 588 packed NVFP4 weights and associated scales, while changing only embeddings and the output head.

| Candidate | File size (GB) | KLD to packed source ↓ |
| --- | ---: | ---: |
| Original packed source | 2.044 | 0 |
| Q8 embedding / Q8 head | 1.460 | 0.002389 |
| Q4_K embedding / Q6_K head | 1.229 | 0.005499 |
| IQ4_XS embedding / Q5_K head | 1.178 | 0.008382 |

The 1.229 GB candidate saves approximately **40% of the original packed file** without changing any of those protected payloads. These are recorded research candidates, not a claim that the automatic pipeline selected every point or that the original runtime's activation behavior is identical. [Method and independent confirmation](https://github.com/magiccodingman/MagicQuant/blob/main/docs/research/anchors-preservation-phase2.md).

### Research: find options for small deployment budgets

The LFM3-1.7B study evaluated 36 unique artifacts on a frozen panel. Under a 900 MB ceiling, an 877 MB research candidate was the best measured General-domain option in the tested set. Under 1,000 MB a reconstructed external recipe won; at other ceilings MagicQuant hybrids or stock baselines won. That is the point: **let the evidence decide**, even when a stock or external recipe is the strongest choice. [Complete size-ceiling table and domain results](https://github.com/magiccodingman/MagicQuant/blob/main/docs/research/phase5.md).

For more published examples, including a 14.98 GB specialized MXFP4 adaptation and cloning ten recipes onto a related fine-tune, see the [model showcase](https://github.com/magiccodingman/MagicQuant/blob/main/wiki/showcase.md).

> All figures are existing campaign measurements, not new benchmarks for this README. Sizes are decimal GB/MB; KLD measures output-distribution divergence from a particular reference (lower is closer), not task accuracy. Compare scores only under compatible reference and evaluation conditions. Validate practical quality and actual runtime memory on your workload.

## How it works

1. **Learn.** Read the real tensor assignments inside stock and optional external quantizations, grouping them according to the model architecture.
2. **Measure.** Test isolated changes and learn which assignments offer useful size/fidelity trades in the selected discovery context.
3. **Predict.** Prioritize promising combinations instead of exhaustively building every possible model. Bounded contextual and rescue mechanisms can explore missed opportunities.
4. **Measure the whole recipe.** Score the assembled model through a compatible loader or reuse an exact measurement. Keep the combinations that earn their space.
5. **Share.** Export a curated release with model cards, measurements and tensor manifests that others can reuse.

**Predictions guide the search. Measured results decide what survives.** A release can include stock baselines, external-derived recipes and MagicQuant hybrids. [Understand the workflow in plain English](https://github.com/magiccodingman/MagicQuant/blob/main/docs/understanding-magicquant.md).

## Install and run

Linux is the tested campaign platform. Windows has automated build, regression and packaged CLI checks; full Windows campaigns have not been validated. Support depends on the model, tensor-group mappings and installed llama.cpp toolchain.

Install the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0), then:

~~~bash
dotnet tool install --global MagicQuant
magicquant --version
magicquant init-config --output config.yaml
~~~

Edit the generated profile for your model, architecture and storage. For example:

~~~yaml
paths:
  model_dir: /data/models/my-model
  scratch_roots:
    - /mnt/nvme-a/magicquant-scratch
    - /mnt/nvme-b/magicquant-scratch
identity:
  architecture_family_name: my-model-family
output:
  output_dir: /data/exports/my-model-MagicQuant
  output_name_prefix: MyModel
learning:
  confirm_tensor_group_profile: true
~~~

Prepare the native toolchain, validate the local configuration and launch discovery:

~~~bash
magicquant initialize-llama-cpp
magicquant pipeline --config ./config.yaml --check-config --strict-config
magicquant pipeline --config ./config.yaml
~~~

Initialization may download/build llama.cpp and install Python dependencies. Use dedicated scratch space; discovery involves repeated large writes and real inference benchmarks. MagicQuant measures GPU execution topologies and reuses compatible evidence to avoid unnecessary work. Read the [setup guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/setup.md), [configuration guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/configuration.md) and [hardware and storage best practices](https://github.com/magiccodingman/MagicQuant/blob/main/docs/best-practices.md).

Update with `dotnet tool update --global MagicQuant`. Pin a package version with `--version X.Y.Z` for reproducible campaigns. The README describes the current main branch; check your installed version before using newer options.

## Choose your workflow

### Discover new quantizations

Use the full pipeline when you want to learn a model's own trade-offs. Standard llama.cpp recipes are available as starting points; optional compatible external recipes (Unsloth is the maintainer's recommended starting point) broaden the search. [Commands](https://github.com/magiccodingman/MagicQuant/blob/main/docs/commands.md) · [External-provider example](https://github.com/magiccodingman/MagicQuant/blob/main/examples/pipeline-external.yaml).

The pipeline records [Brrr performance metrics](wiki/docs/Brrr-Performance.md) automatically. You can also [inspect the timeline](docs/commands.md#pipeline-performance-tracing).
The throughput report separates fresh evaluations from reused results and
shows how much time evaluators spend loaded or running. See [GPU benchmark scheduling](wiki/docs/GPU-Benchmark-Scheduling.md) for how memory and device limits affect concurrency.

### Clone an existing release onto compatible weights

Reuse a published manifest rather than repeating full discovery. Configure the target model and run:

~~~bash
magicquant clone-repository-quants \
  --config ./clone.yaml \
  --source-repo magiccodingman/Qwen3.6-35B-A3B-MagicQuant-GGUF
~~~

Cloning transfers tensor assignments, **not numerical weights or proof of optimality**. It builds and benchmarks the target model locally. [Publishing and cloning guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/manifests-and-cloning.md).

### Protect optimized tensors and choose the learning context

On supported prepared GGUF inputs, freeze original formats while eligible members of the same tensor group remain discoverable. The configured protected payloads must match exactly, including recognized companion scales and options.

~~~yaml
source:
  gguf_path: /path/to/prepared-model.gguf
  freeze_formats: [NVFP4, MXFP4]
discovery:
  anchor_baseline: Q4_K_M
  candidate_max_bit_range: 6
~~~

These are independent opt-ins; the normal model directory and architecture configuration are still required. Q8 remains the default discovery anchor. A family ceiling limits nominal recipes, not every tensor's actual type. The prepared source remains the production evaluation reference. Arbitrary native-map anchors, independent primary optimization references and mixed-source weight transplantation are not supported production workflows in this version. [Prepared-source and anchor configuration](https://github.com/magiccodingman/MagicQuant/blob/main/docs/configuration.md#discovery-anchor-and-prepared-gguf-source).

**Publishing a precision-optimized source?** Use the recommended **QO (Quantization-Optimized)** release designation, for example `Qwen4-35B-A3B-MagicQuant-QO-NVFP4-GGUF`, when preserving designated optimized source tensors and discovering additional compression in the eligible remainder. See the [release naming convention](docs/manifests-and-cloning.md#recommended-release-naming).

### Keep original groups during discovery

MagicQuant can keep individual groups of weights exactly as supplied while compressing others. **ORG** preserves the actual tensor payloads, including mixed precision and scales. An explicit BF16 or F16 override requests one format instead. The normal compression ceiling still applies to learned choices.

Original is on by default. Set `flags.original_group_candidates: false` in YAML or pass `pipeline --no-original-group-candidates` to omit it. See [how Original is measured and cloned](docs/research/original-groups.md).

The smallest isolation probe is a first observation. Before dropping a group, MagicQuant compares measured alternatives against both the model footprint excluding configured fixed components and the bytes that can change in that group. This lets small shared weights compete even when most expert weights stay fixed.

### Know which bytes matter

Imagine a 60 GB download with a 40 GB lookup table on the host. Saving 2 GB on that table makes the download smaller. Saving 2 GB on GPU-resident weights could change which machine can run it. That's why MagicQuant can [hold Engram fixed](wiki/qualified-components.md) and report **trunk**, **main** and **total** separately. Actual VRAM use also depends on the runtime, offload and context.


### Tensor graphing: reuse the weights, not just the recipe

If two candidates differ in one group of weights, why write the other 30 GB twice? **Tensor Graphing** keeps compatible encoded weights and lets eligible benchmarks read a complete recipe directly. Missing encodings can be produced once and reused. Published models are ordinary GGUFs.

An early [LFM3 test](wiki/docs/Tensor-Graphing.md#real-examples-what-did-we-actually-gain) cut native build requests from 25 to 5. Fresh scoring still took longer overall. Where did the time go? A [later pipeline study](docs/research/throughput-saturation.md) cut elapsed time from 760 to 564 seconds across two dual-scratch runs with the same measured frontier. Much of the gain came from preparing the reference sooner. [Brrr](wiki/docs/Brrr-Performance.md) shows where your own run spends its time.

[Learn how tensor graphing works](wiki/docs/Tensor-Graphing.md) · [Configure graphing](docs/configuration.md#tensor-graphing) · [Research and measured results](docs/research/tensor-graphing.md)

### Pick a model today, publish it later

In one [Qwen4 BF16 run](docs/research/mqe046.md), **60** compressed choices earned a place by scored weight size and **63** by deployment size. They shared 59 recipes. That's **64 distinct choices**, with 23 in the compact trunk view. Why two lists? A smaller set of scored weights can still ship with a larger multi-token prediction module (MTP).

Use [the full frontier](docs/publication.md#browse-measured-alternatives) to see what fits your budget. Lower KLD means the model's token probabilities stayed closer to its own reference on the evaluation text. Check task performance separately, especially when comparing different source models.

[Save a selection](docs/publication.md), combine campaigns, preview [comparison charts](docs/publication.md#read-the-quantization-frontier) and review disk cost before building. You can [stream a release to Hugging Face](docs/publication.md#stream-a-publication-to-hugging-face) or share recipes that others can clone. See how [ten recipes transferred to a related fine-tune](wiki/showcase.md#cloning-ten-recipes-on-a-related-model).

## Documentation: start simple, go as deep as you like

| I want to… | Start here |
| --- | --- |
| Understand MagicQuant without reading research papers | [Plain-English guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/understanding-magicquant.md) |
| Download a model or see measured comparisons | [Hugging Face collection](https://huggingface.co/collections/magiccodingman/magic-quant) · [Model showcase](https://github.com/magiccodingman/MagicQuant/blob/main/wiki/showcase.md) |
| Run, configure or publish my own quantizations | [Application guides](https://github.com/magiccodingman/MagicQuant/blob/main/docs/index.md) |
| Learn how MagicQuant avoids redundant model builds | [Tensor graphing](wiki/docs/Tensor-Graphing.md) |
| See why two 293.6 MB savings can have very different costs | [Adaptive tensor grouping](wiki/docs/Adaptive-Grouping.md) |
| Understand prediction, selection and evidence | [Technical and research wiki](https://github.com/magiccodingman/MagicQuant/blob/main/wiki/index.md) |
| Inspect exact experiments, failures and limitations | [Research campaigns and ledger](https://github.com/magiccodingman/MagicQuant/blob/main/docs/research/README.md) |
| Extend the engine | [Architecture](https://github.com/magiccodingman/MagicQuant/blob/main/docs/architecture.md) · [Contributor guide](https://github.com/magiccodingman/MagicQuant/blob/main/CONTRIBUTING.md) |

## Support the project

I build and maintain MagicQuant on the side, for free. Developing it and experimenting with quantizations has put a frankly ridiculous amount of terabytes written (TBW) on my drives! My Hugging Face storage is also creeping toward its cap, so there will eventually be more storage to fund. If this project helps you, [supporting the work](https://sayou.biz/support) helps with those costs. Anything helps and is always appreciated. ❤️

## License

MagicQuant is open source under **GNU AGPL version 3 only** (`AGPL-3.0-only`). Commercial use is permitted subject to its terms; distribution and remote interaction with modified versions carry source-availability obligations. See the [license](https://github.com/magiccodingman/MagicQuant/blob/main/LICENSE).

Model weights, generated GGUFs, datasets, and external dependencies retain their applicable licenses. See [third-party notices](https://github.com/magiccodingman/MagicQuant/blob/main/THIRD-PARTY-NOTICES.md).
