# Adaptive grouping: what if half the group was the problem?

You find a way to shave 293.6 MB off a model. Then you find another way to save **exactly the same amount**. Which one do you keep?

Here’s what happened when we tried two different subsets of the feed-forward network (FFN) down projections on Qwen4-35B-A3B NVFP4.

| Change from the same starting recipe | Saved | Increase in mean KLD |
| --- | ---: | ---: |
| First subset | 293.6 MB | 0.009331 |
| Second subset | 293.6 MB | 0.017583 |

Lower KLD means the model’s next-token probabilities stayed closer to the reference. The first change added about **47% less divergence** for the same savings. That percentage describes the extra damage from the swap. It says nothing about a 47% improvement in overall model quality.

Now imagine the only choice you gave the predictor was “change the entire group or leave it alone.” How would it pick the first subset?

**It couldn’t. We never gave it that choice.**

## Why keep groups at all?

Suppose there are 40 layers and we have two ways to encode one weight in each layer. Choosing independently gives us over a trillion combinations for that one role. Good luck benchmarking those before the heat death of the universe.

Groups give MagicQuant a practical starting point. It learns how other quantizations allocate precision, measures isolated changes and predicts which combinations deserve a real benchmark. When predictions miss, the existing granular fallback can still look for smaller wins using the choices it already has.

Adaptive grouping asks a different question. Could we make a useful new choice by taking **part** of a measured recipe?

## Borrow a few layers

Start with a measured model you like, called the **parent**. Find another measured recipe, the **donor**, that treats some tensors differently. Here’s a deliberately tiny example using two formats.

| Recipe | Layer 0 | Layer 1 | Layer 2 | Layer 3 |
| --- | --- | --- | --- | --- |
| Parent | Q8 | Q8 | Q8 | Q8 |
| Donor | Q6 | Q6 | Q6 | Q6 |
| Try early layers | Q6 | Q6 | Q8 | Q8 |
| Try late layers | Q8 | Q8 | Q6 | Q6 |

Compare both halves against the same parent. Even if the entire swap looked awful, one half might be cheap enough to keep. If the results differ substantially and a half improves the trade-off, MagicQuant can split that half again.

[Tensor graphing](Tensor-Graphing.md) makes this practical. MagicQuant can assemble a selection of existing encoded tensors and score it without writing a full standalone GGUF for every idea. A new combination can still need inference. An identical combination with compatible evidence can reuse its measurement.

## How do we decide where to split?

- **By role.** Shared FFN weights and routed expert weights can react very differently. Up, gate and down projections are separate opportunities. MagicQuant can also try up and gate together in matching layers.
- **By depth or parity.** Compare early and late layers, or alternate by actual layer number. If only layers 2, 4 and 7 changed, the even subset is 2 and 4.
- **By publisher agreement.** Suppose two publishers use the donor’s encoding early but disagree later. That gives us a reason to test the early layers separately. Nearby compatible variants from one repository owner get one vote. Conflicting equally close variants abstain for that tensor. A vote suggests an experiment. The benchmark determines whether it helped.

A result can improve the frontier even when it’s **larger than its parent**. Imagine a 19 GB model and a 21 GB model. Restoring some original weights might produce a 19.8 GB version with lower divergence than anything else that fits under 20 GB. That’s useful to someone with a 20 GB ceiling.

## What happens to frozen tensors?

Original (ORG) means “use the actual source representation here.” One source might contain BF16 attention weights, NVFP4 expert banks and F32 scales. Restoring the original group preserves that mixture.

Explicitly protected tensors stay fixed. A conditional format freeze can allow an eligible smaller provider assignment under the competitive policy. A strict freeze prevents that substitution. Splitting a group grants no extra permission to change its members.

## The 291 MB saving that mostly disappeared

An early Qwen4 proposal appeared to save 291.1 MB. After holding the multi-token prediction (MTP) block constant, the evaluated trunk accounted for just **21.6 MB**. The general benchmark never exercised that block.

For the reviewed Qwen4 source and evaluator, MagicQuant keeps inactive MTP native. Read the size columns in steps.

| What do I want to know? | Original NVIDIA example, decimal GB |
| --- | ---: |
| Scored trunk including container overhead | 23.83 |
| Add native MTP if loaded | +1.72 |
| Deployment before Engram | 25.55 |
| Add Engram and its scale | +20.48 |
| Complete file | 46.03 |

These are encoded bytes. Actual VRAM also depends on placement, context and runtime buffers. A general KLD score cannot tell you how well speculative decoding works.

## Follow a run

The [incremental Qwen4 settings](../../docs/configuration.md#incremental-qwen4-discovery) are opt-in and require the reviewed source, evaluator and tensor inventory. Ordinary discovery remains available independently.

| Stage | Question |
| --- | --- |
| A1 · Ordinary | What did prediction, anomaly and synergy searches, and fallback find with the usual groups? |
| A2 · Native fidelity | What can we trim from the original, or restore into a smaller model? |
| A3 · Adaptive | Which parts of a group deserve different treatment? |
| A4 · Expanded | Do alternating layers or combinations of promising changes help? |
| Combined | Which measured choices survive together before manual selection? |

Open `magicquant-manifest/increments` under the output directory. Compare successive frontiers at the same size ceiling, then ask how many bytes you saved at the same KLD. Check the exact recipe and parent when two rows share a familiar name. A new point can fill a gap without beating the old model at identical size.

For a full continuation, keep the same profile, databases, inventory, calibration and evidence. A frontier-only restore omits earlier validation misses that could seed new experiments. Some planning can repeat even when scoring is reused.

## Did the experiment work?

In the independent MQH002 screen, 223 scores included seven matched controls. Combining those measurements with the historical frontier added 74 distinct trade-offs. **53 of those 74** used an FFN group absent as a whole from the observed inventory. That’s why simply asking the predictor to try harder wouldn’t have been enough.

Those are exploratory results from saved measurements. They don’t establish what the integrated search will find. If an existing publisher’s recipe still wins a band, it keeps the credit.

[Read the experimental notes](../../docs/research/mqe039.md#independent-grouping-experiment) · [Back to the wiki](../index.md)
