# Discovery anchors and immutable tensor preservation

This campaign starts at `2c9b18ad30ffdddfd0f3ee1faa62b1c6e47edd50`, the merge of the LFM3 discovery research. The campaign retains the previous measurements and the [native representation proposal](native-representation.md). MagicQuant searches for useful size and fidelity trade-offs. A null result establishes the outcome of a particular model, search budget, and evaluation protocol.

## Configuration

The ordinary run keeps Q8_0 discovery, existing baseline eligibility, native-source evaluation, and no freezing. The new controls are independent.

```yaml
discovery:
  anchor_bit_range: 4
source:
  gguf_path: /path/to/prepared.gguf
  freeze_formats: [NVFP4, MXFP4]
```

Equivalent options are `--anchor-bit-range 4`, `--source-gguf /path/to/prepared.gguf`, and `--freeze-formats NVFP4,MXFP4`. Use `discovery.anchor_baseline: Q4_0` or `--anchor-baseline Q4_0` for an explicit built-in anchor. If both anchor settings are present, their nominal families must agree. Unavailable or calibration-dependent selections without usable imatrix fail with a diagnostic. An explicit policy caps ordinary built-in and custom candidate families and includes the selected anchor. A recipe assigned to a nominal family can use more precise tensors. Native exact restoration and other existing individually configured precision controls retain their own semantics.

The prepared GGUF supplies construction and evaluation reference tensors. The model directory still supplies the existing model identity and architecture inputs. Source and freeze policy produce a separate evidence scope. Protected source types win over generated candidate assignments, including learned overrides. Exact-map builds reject conflicting assignments. Builds compare the encoded type, shape, length and SHA-256 of each protected payload and any corresponding `.scale` or `.input_scale` tensor. GGUF per-tensor options tied to protected names are compared too. A mismatch fails the build and removes the artifact before benchmarking or publication. Unknown format names fail. A valid format with no matches contributes zero protected tensors.

## Evaluation

Write P for the evaluation reference, Q for the discovery anchor, and R for a candidate. Current paired measurements can report D(P‖R) and D(P‖Q). Their difference is a change in reference-relative damage. Direct D(Q‖R) needs its own anchor logits. Packing equivalence is evaluated by comparing encoded values and scales after reversing the layout transform. Runtime equivalence requires an independent backend and tokenizer-matched observations.

## Initial observations

A pinned llama.cpp conversion of the calibrated Qwen3 1.7B checkpoint produced 196 NVFP4 tensors and 392 companion scales. An explicit Q4_0 carrier retained all 588 protected payloads, while changing two eligible BF16 tensors. The GGUF decreased from 2,043,860,608 to 1,229,483,648 bytes. On eight holdout chunks, reference-relative mean KLD was 0.004939 ± 0.000191. These figures measure the tested recipes on the pinned ROCm route.

Both Google Gemma 3 1B IT QAT inputs returned HTTP 401 without authorized Hugging Face credentials. The explicit Q4_0 policy can be exercised with LFM3, while QAT-target comparisons require the actual Gemma inputs. Arbitrary external or exact-map discovery anchors are future work.

### Packed conversion and exact-map validation

The separate reverse-layout verifier recovered all 1,409,286,144 FP4 codes and 88,080,384 block-scale codes from the GGUF. It also verified the 392 scalar companions against the float32 inverse of each compressed-tensors global scale. This proves representational recovery for this checkpoint and the corresponding weight coefficients under that scale convention. It does not establish agreement with the original runtime's activation quantizer or kernels. The opt-in application smoke rebuilt the artifact through the normal export and exact-map paths, checked all protected hashes, and rejected explicit Q8_0 and IQ3_S replacements.

### LFM3 nominal-anchor controls

Each row uses the same pinned converter and quantizer, the same BF16 reference, and separate eight-chunk discovery and holdout text. Perplexity is reported on the held-out paired token set. These controls compare anchors before crediting any hybrid search benefit.

| Anchor | GGUF bytes | Discovery KLD | Holdout KLD | Holdout PPL |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 1,846,238,560 | 0.005542 | 0.005643 | 24.2554 |
| Q4_K_M | 1,099,627,872 | 0.114970 | 0.120825 | 25.8978 |
| Q4_0 | 1,049,615,712 | 0.235019 | 0.260412 | 32.3999 |

Q4_0 saves 50,012,160 bytes versus Q4_K_M and costs 0.139587 additional holdout mean KLD. Both labels describe a nominal family. These results give a concrete reason to preserve automatic family preference and offer an explicit override for checkpoints trained for a specific representation.

Fully protected groups are omitted from shape checks and discovery. A source with every tensor protected exits before benchmarking or producing candidates. Mixed groups continue to use the assignable subset for compatibility, while construction checks the entire protected payload set.

Size-only final export reuse is disabled when a prepared source or freeze selector is configured. Benchmark and clone evidence use the source and preservation policy identity. External reference links denote the external artifact and do not assert local preservation.

The direct Q4_K_M-to-Q4_0 holdout comparison on LFM3 was 0.345896 mean KLD (reported standard error 0.011087). Subtracting the two BF16-relative values gives 0.139587. The observed difference illustrates why the direct and reference-relative metrics must remain separate.

The pinned Gemma 3 GGUF projection and normalization names fit the existing tensor profile in an offline fixture. Sidecar detection now recognizes an explicit Gemma conditional-generation architecture and vision config without treating Gemma 3 CausalLM as a multimodal model. Physical QAT model compatibility and performance remain gated.
