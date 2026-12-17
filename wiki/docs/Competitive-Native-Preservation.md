# Competitive Native Preservation: Preserve It or Beat It

> Implementation reference: [PR #29](https://github.com/magiccodingman/MagicQuant/pull/29). This guide describes that implementation; the feature requires a build containing it.

## Why freeze something in the first place?

Imagine someone hands us a model whose experts are already optimized in NVFP4, but whose attention weights are still BF16. Why should we throw away the existing optimization just to reproduce somebody else's Q8 recipe? And why should we assume that the NVFP4 experts can never be compressed further?

Those are two different questions. MagicQuant can preserve the original representation and also learn whether a smaller alternative deserves to replace it.

**Preservation is a useful starting point, not necessarily the end of discovery.**

The authoritative prepared GGUF supplies both the numerical weights and the evaluation reference. External providers supply tensor assignments, not replacement weights or transferable quality scores.

## Three kinds of preservation

| Policy | Meaning |
| --- | --- |
| Mutable | Learn supported external assignments normally, subject to the source-relative group size rule. |
| Competitive format freeze | Keep the native encoding in the preserved clone; allow genuinely smaller, lower-bit alternatives in the competitive clone. |
| Strict freeze | Keep the exact native bytes in both branches. Explicit tensor-name protection and recognized companion protection are not released by external learning. |

Format freezes are competitive by default for external learning in PR #29. Set `source.strict_external_freeze_formats: true` to retain the original strict format-freeze behavior. Exact-name freezes remain strict.

## What does a Q3 recipe actually mean?

A donor's label is not a promise that every tensor is Q3. Consider this illustrative donor:

| Tensor | Authoritative type | Donor assignment | Preserved clone | Competitive clone |
| --- | --- | --- | --- | --- |
| Attention | BF16 | Q8_0 | Q8_0 | Q8_0 |
| Expert gate | NVFP4 | Q3_K | NVFP4 | Q3_K |
| Expert up | NVFP4 | Q4_K | NVFP4 | NVFP4 |
| Expert down | NVFP4 | IQ2_S | NVFP4 | IQ2_S |
| Engram (strict) | F8_E4M3 | Q4_K | F8_E4M3 | F8_E4M3 |

Assume the proposed lower-bit conversions are supported and shrink their representations. The table illustrates policy, not measured model quality.

Both clones learn the attention assignment. Only the competitive clone explores smaller expert encodings. Q4_K is not an upgrade we need to try against NVFP4: both belong to the nominal four-bit family. Q8, Q6 and Q5 requests likewise leave the frozen NVFP4 payload alone.

A mixed group has no single native precision. Compare each tensor with its own original format. Nominal bits are a first filter; exact native block geometry and encoded bytes determine whether an eligible conversion actually saves space.

If both clones resolve to the same effective map, there is only one candidate to measure. Keep both origins as provenance, not as redundant work.

## How do I read the model names?

A short label such as `UD-P-Q5_K_XL` identifies the preserved Unsloth-derived policy. `UD-C-Q3_K_XL` identifies its competitive counterpart. The **P** or **C** comes before the donor quant label, so the actual GGUF filename remains readable, for example `Qwen4-35B-A3B-UD-C-Q3_K_XL.gguf`.

P and C tell you which policy produced the recipe. To learn which tensors actually changed, inspect the manifest. MagicQuant hybrids keep their usual `MQ-Q…_1` naming because they can combine both kinds of learned groups. Read the [release naming guide](../../docs/manifests-and-cloning.md#individual-gguf-names) for more examples.

## Why compare group sizes?

Imagine a group originally occupies 100 MiB, including its required companions. A donor requests a layout occupying 120 MiB. We are trying to compress the authoritative source, not inflate it to reproduce a donor's label.

Reject that group alternative before construction and restore its native assignments. Another group in the same donor might shrink from 100 MiB to 70 MiB; keep that useful knowledge. Equal-size ordinary mutable alternatives may compete, but a competitive frozen tensor must actually shrink and move to a lower nominal precision.

The comparison uses projected encoded payload bytes from native block geometry, including required companions, not a rough parameter-count times nominal bits estimate. It is a search policy, not a theorem that larger encodings can never improve measured behavior.

## What about NVIDIA's external scales?

NVFP4 is not just a bag of four-bit numbers. The supported prepared layout includes packed weight blocks and separate F32 weight and activation scales. In the pinned runtime, the weight scale is applied independently of the block encoding.

```text
Preserved:    original NVFP4 blocks + original F32 companions
Competitive:  smaller encoded blocks + original F32 companions
```

The encoder decodes native blocks into bounded FP32 row batches and re-encodes those values. It does not fold the external weight scale into the new blocks and then apply it again. The runtime retains its scale handling. Activation scales are separate; they are not assumed to be weight multipliers. Unsupported companion geometry or unknown tensor-option semantics retain the native representation.

This is not recovering the original BF16 checkpoint. We are compressing the values represented by the prepared source. Whether prior quantization-aware optimization makes a particular expert more or less tolerant of additional compression is a question for measurement.

## How does this become a hybrid?

```text
Pinned donor tensor map
          |
Resolve against authoritative source
       /                    \
Preserved clone       Competitive clone
       \                    /
  Deduplicate effective maps
          |
  Learn useful group alternatives
          |
  Isolation / prediction / combinations
          |
  Tensor Graphing + real evaluation
          |
  Measured frontier and exact export
```

The two clones are not indivisible recipes. A useful group assignment can survive even if its complete donor clone loses. The prediction engine can propose a hybrid keeping the native gate but compressing the down projection. A new combination still needs compatible measurement evidence; isolated results do not prove its quality.

[Tensor Graphing](Tensor-Graphing.md) makes this economical: native payloads already exist, and compatible newly encoded tensors can be reused across clones and hybrids. The final model is an ordinary GGUF with the exact effective assignments. Competitive clone replay records the authoritative source digest and source/output layouts; it must not silently substitute a different source or thaw an explicitly protected tensor.

## A real motivating example: NVIDIA Qwen4

The prepared NVIDIA source reported in the campaign inventory contains 16.88 GiB of NVFP4 expert payload, 6.82 GiB of BF16, 89.1 MiB of F32 and 19.07 GiB of FP8 Engram. Strictly preserving the experts would leave much of the non-Engram payload outside additional compression discovery. Competitive preservation makes eligible expert encodings candidates while keeping the native expert layout available. The Engram remains strictly protected in this campaign.

High-precision donor recipes are still valuable: they can teach useful BF16-to-Q8 assignments without touching the NVFP4 experts. Lower-bit recipes can additionally propose expert compression. MagicQuant decides which measured trade-offs survive.

## What has actually been verified?

The [PR #29 CPU fixture](https://github.com/magiccodingman/MagicQuant/pull/29) used a nontrivial external weight scale of 3.25 and activation scale of 0.375. Native and graph encoding emitted identical Q3_K payloads; the pinned CPU loader accepted mixed NVFP4/Q3_K layouts. The original companions and strictly protected data were retained. This is evidence of construction correctness on the tested layout, not a full-model quality or speed result.

No full-model savings or fidelity result is claimed here. The production campaign measures those outcomes against its authoritative reference.

## Configuration and migration

See [prepared GGUF source configuration](../../docs/configuration.md#discovery-anchor-and-prepared-gguf-source). With a build containing PR #29, use format freezes for competitive protection and exact tensor names for strict protection. For example:

```yaml
source:
  gguf_path: /models/prepared.gguf
  freeze_formats: [NVFP4]
  strict_external_freeze_formats: false
  freeze_tensor_names: [per_layer_token_embd.weight]
```

The tensor name is a Qwen4 example; inspect your own source for the correct exact names. Do not also list competitively protected expert weights as exact-name freezes. Recognized scale companions remain protected. A fresh discovery namespace avoids the existing external baseline ID ceiling on large historical inventories; retain only compatible evidence and preparation inputs when transitioning an existing campaign.

**The point is not to assume the native quantizer got it wrong. It is to give its original decisions a fair chance to compete with genuinely smaller alternatives.**
