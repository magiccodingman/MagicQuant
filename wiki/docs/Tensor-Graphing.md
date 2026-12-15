# Tensor Graphing: Stop Rebuilding the Same Model

## Reusable tensor payloads, real benchmarks, and ordinary GGUFs

MagicQuant spends a lot of its time asking variations of one question:

> What happens if we change this part of the model and leave everything else alone?

That is how isolation learning works. It is also how we test promising hybrids, investigate anomalies, and check whether protecting a particular group of tensors is worth the extra bytes.

But there is something rather absurd about doing that with traditional GGUF construction. If we change one small part of a 30 GB model, why should we have to build another 30 GB file just to answer the question?

**Tensor graphing is MagicQuant's answer to that problem.** It separates the numerical contents of a model from the recipe describing which contents to use.

This is not a new quantization format, a different prediction algorithm, or a new model architecture. It is a way to reuse the exact work we have already done, while still measuring the resulting model for real.

---

## The one-page mental model

Imagine three candidate GGUFs for the same source model. They all have the same large body of weights, but we want to explore two small parts of the model.

| Illustrative part | Candidate A | Candidate B | Candidate C |
| --- | --- | --- | --- |
| Unchanged weights (8 GB) | Same | Same | Same |
| Attention payload (1 GB) | A1 | A2 | A1 |
| Feed-forward payload (1 GB) | F1 | F1 | F2 |
| Complete model | 10 GB | 10 GB | 10 GB |

For simplicity, pretend the alternative encodings have the same size. These are illustrative numbers, not a benchmark.

With ordinary standalone construction, we create three complete files:

```text
A.gguf  [ common 8 GB ][ A1 ][ F1 ]
B.gguf  [ common 8 GB ][ A2 ][ F1 ]
C.gguf  [ common 8 GB ][ A1 ][ F2 ]

30 GB of model payloads written across three builds.
```

But look at the duplication. Candidate B only changes attention. Candidate C only changes the feed-forward part. All three models contain the same 8 GB of common weights.

What if we stored each distinct payload once and represented the candidates as references to those payloads instead?

```text
             Reusable payloads
             -----------------
             Common (8 GB)
              A1 (1 GB)     A2 (1 GB)
              F1 (1 GB)     F2 (1 GB)

            Candidate recipes
            -----------------
     A --------> Common + A1 + F1
     B --------> Common + A2 + F1
     C --------> Common + A1 + F2

12 GB of distinct model payloads.
```

The graph is the relationship between those recipes and their reusable payloads. The weights aren't approximated, combined mathematically, or replaced by pointers inside the final published model. Each recipe still describes one complete model.

In this deliberately simple example, there are 18 GB of repeated payloads we need not write into separate candidates if the runtime can evaluate the recipes directly. In reality, some payloads already exist in the source GGUF, some need to be encoded, and some additional space is needed for indexes, headers, calibration and retained evidence. The total storage cost depends on how much overlap actually exists.

If A wins and B and C lose, the user receives a normal 10 GB GGUF for A. There is no need to distribute the graph to run that model.

---

## Why this is especially useful for MagicQuant

A normal quantization job might create Q8, Q6, Q5 and Q4 once each. MagicQuant does considerably more than that.

It discovers individual group behavior, recombines learned assignments, checks contextual interactions, and measures candidates that might improve the size/fidelity frontier. Many of those requests deliberately leave most of the model unchanged.

Consider an isolation measurement with a Q8 carrier:

```text
                        Attention    FFN-down    Everything else
Q8 carrier              Q8           Q8          unchanged
Isolation sample 1      Q6           Q8          unchanged
Isolation sample 2      Q8           Q5          unchanged
Hybrid                  Q6           Q5          unchanged
```

The quant types here are shorthand. Actual group assignments can contain multiple formats and are resolved per named tensor.

The hybrid may be a new model configuration that nobody has tested before. Yet every encoded tensor it needs may already exist from the isolation work.

That's the interesting part: **a new combination does not necessarily require any new quantization.** It does require a new evaluation if compatible evidence for that exact model is absent. Interactions between groups are exactly why the [prediction engine](Prediction-Engine.md) cannot simply add isolated measurements together and declare victory.

---

## What actually goes into a tensor graph?

There are three distinct kinds of reusable knowledge.

| Concept | What it tells us |
| --- | --- |
| Tensor inventory and payload | Where verified weight bytes live, which tensor they represent, their shape, encoded type, length and digest. |
| Recipe | Which exact payload belongs at each named tensor position in the candidate, including the source and projected GGUF metadata. |
| Evaluation evidence | What happened when that complete recipe was measured under an identified reference, corpus, runtime and execution plan. |

The first two describe the model's construction. The third describes its measured behavior.

### A tensor type is not an identity

Imagine two files both contain `blk.18.attn_q.weight` in Q6_K. Are the bytes interchangeable?

Not necessarily. The original weights might differ, the importance matrix might differ, or the quantizer and its options might differ. Even two files with the same tensor names and quantization labels can contain different numbers.

MagicQuant indexes actual payloads from the prepared native GGUF in place, along with eligible retained GGUFs and generated packs. An encoding contract identifies the source, calibration, native encoding and applicable tensor geometry. A verified payload digest identifies the resulting bytes. Together, these allow MagicQuant to find work it can safely reuse rather than assume equivalent names mean equivalent weights.

When an eligible variant is missing, the qualified encoder can create just the missing tensor representation from the authoritative source (with the active imatrix where applicable). It retains the result in a verified pack for later requests. Unsupported encodings fall back to ordinary native quantization.

This is not a way to freely substitute weights from a different model. Cloning a recipe to a fine-tune still requires constructing and measuring against the new source. [Learning from existing quantizations](Learning-From-Existing-Quantizations.md) explains that distinction.

### Protected tensors are part of the recipe too

Suppose we have an already optimized packed tensor, or a large independently qualified component such as Qwen4's Engram table. We want to keep those exact authoritative bytes while searching around them.

The recipe resolves the source preservation policy before construction. A protected tensor keeps its original payload even if an otherwise eligible group override requests another representation. A graph can therefore reuse a protected payload across many candidates without re-encoding it. That does not prove that changes to surrounding weights are harmless: the complete candidate still needs to be measured.

See [independently qualified components](../qualified-components.md) and [prepared-source preservation](../../docs/configuration.md#discovery-anchor-and-prepared-gguf-source).

---

## From a prediction to a real benchmark

There are several ways MagicQuant can reach the same real measurement. They are not all the same optimization.

```text
                Candidate chosen for measurement
                              |
                    Resolve exact tensor map
                              |
                   Try verified graph preparation
                         /             \
                   Eligible          Unsupported
                       |                  |
                 Verified recipe      Native quantizer
                       |                  |
            +----------+----------+       |
            |                     |       |
     Qualified selected      Assemble ordinary GGUF
          loader                  |       |
            |                     +---+---+
            |                         |
       Real evaluation         Ordinary evaluation
            |                         |
            +------------+------------+
                         |
                 Measured candidate
                         |
              Independent finalist checks
                         |
                 Ordinary GGUF export
```

- **Graph assembly:** instead of re-encoding the entire candidate, assemble the verified payloads into a standalone GGUF. The ordinary llama.cpp loader can score it. Full-file writes are still involved.
- **Selected loading:** when the supported loader and construction/evaluation qualification match, load the exact recipe's payloads from their existing backing files. Score the complete model without writing a full temporary GGUF first.
- **Ordinary construction:** when graph preparation cannot establish compatibility, build with the native quantizer and benchmark using the ordinary route.

If a selected evaluation cannot be admitted or fails its checks, MagicQuant can fall back to a verified standalone reconstruction or conventional build. The engine does not need to give up on a promising candidate just because the faster path is unavailable.

There is also a fourth opportunity: compatible, already-measured evidence can sometimes avoid a repeated evaluation entirely. It has its own stricter identity and verification requirements. A warm tensor inventory does **not** automatically mean a warm score cache. The [measurement evidence guide](../../docs/measurement-evidence.md) goes deeper into the distinction.

### How can we trust a graph benchmark?

A recipe's exact payload identity is necessary, but is not enough on its own. To qualify selected loading, MagicQuant compares it against an independently constructed ordinary GGUF under matched numerical conditions.

That includes the reference logits, scored positions, corpus, runtime and libraries, relevant evaluation settings, and actual hardware placement. Independently qualified composition classes can cover new combinations of witnessed payloads within the admitted encoder and runtime conditions; they cannot give arbitrary tensor combinations a blanket pass.

The first fresh witness score and the first fresh novel composition in a class get paired ordinary checks in a campaign. A failure suspends further fresh selected scoring for that class. Finalists in calibrated graph discovery are independently reconstructed and scored through the ordinary path before release selection.

An exact tensor and metadata match can establish structural equivalence even when file layout produces a different whole-file hash. The two artifact identities are still recorded separately.

**Predictions remain predictions. Graph evaluations are real evaluations. Final release truth is independently measured.**

---

## Real examples: what did we actually gain?

### LFM3-1.7B — change one tensor, not 287

In a calibrated Q8_0 carrier, the researchers changed only `blk.18.attn_q.weight` to Q6_K.

| Exact payload | Bytes |
| --- | ---: |
| Original Q8_0 attention tensor | 4,456,448 |
| New Q6_K attention tensor | 3,440,640 |
| Difference | 1,015,808 |

The other **286 tensor payloads matched** the ordinary Q8 control. Two ordinary and two selected evaluations of the new construction matched every one of their 15,345 scored positions. This is a real example of the isolation idea: create the one missing encoding, reuse the unchanged payloads, and evaluate the resulting complete model. It establishes construction and numerical parity on the tested route, not that this particular swap was a quality winner.

Source: [Calibrated production discovery and paired controls](../../docs/research/tensor-graphing.md#mq-020b-calibrated-production-discovery).

### LFM3-1.7B — the same experiment with fewer full builds

The matched MQ-020C production rehearsal compared ordinary construction with graph-first discovery.

| Measurement | Conventional | Cold graph, fresh scores | Warm graph, fresh scores | Warm graph + compatible scores |
| --- | ---: | ---: | ---: | ---: |
| Native full build requests | 25 | 5 | 5 | 5 |
| Fresh selected discovery requests | 0 | 19 | 19 | 0 |
| Discovery requests reusing scores | 0 | 0 | 0 | 17 |
| Elapsed time | 539.98 s | 558.34 s | 615.73 s | 306.89 s |
| Curated survivors | 3 | 3 | 3 | 3 |

All four arms matched the 18 distinct reported General benchmark comparisons and measured frontier. The graph arms retained three independent native finalist builds, and the frozen comparison included native final exports. The later implementation also supports graph export.

We reduced full native build requests by **80%**. The cold run began scoring earlier; the warm fresh run needed no new pack writes. Yet neither fresh-score graph arm finished faster than the conventional control. The compatible-score arm was about 43% shorter overall, but that includes evidence reuse, not merely faster construction.

That is an important result. Graphing removed redundant work, but the surrounding preparation, validation, I/O, and scheduling still mattered.

Source: [MQ-020C matched graph-first discovery](../../docs/research/pipeline-performance-acceptance.md#mq-020c-matched-graph-first-discovery).

### LFM3 — what happens when the evaluator has work ready?

Follow-up engineering addressed preparation and scheduling overhead. A later matched, warm, 32-map production-scheduler batch used the same compatible encoding inventory and compared one evaluator slot with three:

| Evaluator slots | Batch wall time | Fresh evaluations/hour |
| --- | ---: | ---: |
| One | 156.14 s | 737.81 |
| Three | 80.42 s | 1,432.46 |

Nearly **1.94× the throughput** for that bounded batch, with the same evaluation identities and positional traces. Both arms had 4,896 encoding hits and no misses.

This is the opportunity opened up by ready-to-use recipes and measured scheduling: keep the evaluators supplied with useful work. It is not a universal three-slot recommendation, or a 1.94× speedup for an entire campaign. GPU fit, dependencies, disk reads, and the next candidate being ready still matter.

Sources: [Throughput and preparation research](../../docs/research/throughput-saturation.md#sustained-warm-production-panel-and-brrr-v12) · [GPU benchmark scheduling](GPU-Benchmark-Scheduling.md).

### Qwen4 — when even the unchanged portion is enormous

The official revised Qwen4 BF16 source indexed in the research is over 112.81 GB with 912 tensors. Its BF16 Engram table alone is about 40.96 GB.

On the qualified lazy-placement route, the table is a host-side lookup component rather than ordinary GPU-resident model weights. If we keep it unchanged, writing another copy of those bytes for each candidate is a particularly expensive way to test a change somewhere else.

A matched four-recipe selected archival replay achieved 13.49 fresh evaluations/hour through the production scheduler versus 13.60/hour in an independently prepared replay. All four full positional digests matched. Neither window produced a native build or GGUF output. That's about 99.2% of the observed prepared rate for that specific recipe mix and physical route.

It is not a measurement of an entire Qwen4 discovery campaign or a claim of 99.2% GPU utilization. The detailed study also found expensive ordinary control writes and variable load times. Qualification and recovery remain part of the cost of getting a trustworthy result.

Sources: [Indexed native source](../../docs/research/tensor-graphing.md#restartable-source-inventory) · [Qwen4 matched selected archival replay](../../docs/research/qwen4-tensor-graph-cutover.md#matched-selected-archival-replay).

---

## What tensor graphing does and does not mean

**For researchers and model builders:**

- Less redundant native encoding and temporary full-model writing for eligible requests.
- Reusable exact tensor variants, including across restarts when the backing bytes and inventory remain available.
- The ability to investigate new combinations of existing encodings without necessarily rebuilding the entire model.
- Exact projected standalone size from a resolved recipe, including container alignment and metadata.

**For people downloading the finished GGUF:**

- You still get a normal standalone model suitable for a compatible llama.cpp runtime. You do not need MagicQuant's inventory or selected loader to consume it.
- Graphing itself does not make the GGUF smaller, improve its intelligence, or accelerate its token generation. Discovery may find better numerical trade-offs; graphing helps perform that discovery more efficiently.

The graph is not an ONNX graph, a neural network computation graph, or a technique that guarantees shared VRAM across inference processes. The graph does not eliminate the model's actual evaluation workload. Distinct encodings can still occupy substantial disk space; storage savings during discovery are not the same as final download size, model-buffer memory or total inference memory.

Support is deliberately qualified: the calibrated dense LFM3 path and witnessed Qwen4 routes have specific encoder, runtime and placement contracts. Persistent evidence reuse is route-specific; do not extrapolate availability from one model or test to another.

---

## Using and preserving the graph

Tensor graphing is opt-in. Start with the [tensor graph configuration](../../docs/configuration.md#tensor-graphing) for the current settings, compatible toolchain and qualification requirements. An inventory alone indexes reusable state; enabling it is not sufficient to enable every selected evaluator route.

Keep the inventory directory durable. The database knows where the payloads are, but it does not contain all their weight bytes. Retain the authoritative GGUF, necessary packs, calibration and evidence, including evaluation logs required for compatible score reuse. Don't put this state in disposable scratch or assume that backing files are safe to delete because a campaign finished. Use the [storage and retention guide](../../docs/storage.md#tensor-inventory-and-donor-packs) and [inventory backup command](../../docs/commands.md#back-up-a-tensor-inventory) before maintenance.

To understand performance on your own machine, look at new encodings versus hits, native builds, evaluator work, resource waits, final verification and complete elapsed time. [Pipeline performance tracing](../../docs/commands.md#opt-in-pipeline-performance-tracing) exposes these separately.

For the full numerical protocols, source identities, failed attempts and admission boundaries, see the [tensor graph research record](../../docs/research/tensor-graphing.md), [Qwen4 expert pack qualification](../../docs/research/qwen4-expert-encoder.md) and [campaign research index](../../docs/research/README.md).

The philosophy remains the same: **MagicQuant learns from the evidence, spends compute where it matters, and publishes what actually survives.** Tensor graphing just means we don't have to keep doing the same expensive work to get there.
