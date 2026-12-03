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

The initial Gemma downloads returned HTTP 401. The owner provided the higher-precision checkpoint and the authenticated Hugging Face session later allowed the pinned official GGUF to be retrieved. Arbitrary external or exact-map discovery anchors are future work.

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

Fully protected groups are omitted from shape checks and discovery. A source with every multidimensional tensor protected exits before benchmarking or producing candidates. Mixed groups continue to use the assignable subset for compatibility, while construction checks the entire protected payload set.

Size-only final export reuse is disabled when a prepared source or freeze selector is configured. Benchmark and clone evidence use the source and preservation policy identity. External reference links denote the external artifact and do not assert local preservation.

The direct Q4_K_M-to-Q4_0 holdout comparison on LFM3 was 0.345896 mean KLD (reported standard error 0.011087). Subtracting the two BF16-relative values gives 0.139587. The observed difference illustrates why the direct and reference-relative metrics must remain separate.

The pinned Gemma 3 GGUF projection and normalization names fit the existing tensor profile in an offline fixture. Sidecar detection now recognizes an explicit Gemma conditional-generation architecture and vision config without treating Gemma 3 CausalLM as a multimodal model. The actual user-provided checkpoint identifies as text-only Gemma 3 and exposed the false positive in untouched main.


### Gemma 3 QAT matched measurements

The higher-precision QAT input is revision `a6692c1945954f4aa39a17b8dfba4a7e62db3d4f`. The official Q4_0 GGUF is revision `d1be121d36172a4b0b964657e2ee859d61138593`. They share all 340 tensor names and shapes. Both the local and official Q4_0 artifacts assign 182 weights to Q4_0 and 157 tensors to F32. The tied token embedding uses Q8_0 locally and F16 in the official artifact. Rebuilding all 340 assignments against the local source reproduced the type map, while all tensor byte hashes differed. Sampled official floating-point values had finer precision than the local BF16-derived values. The two artifacts are separate references.

| Gemma control | GGUF bytes | BF16-reference holdout KLD | Official-reference holdout KLD |
| --- | ---: | ---: | ---: |
| Local Q8_0 | 1,069,306,656 | 0.003118 | 0.151107 |
| Local Q4_K_M | 806,058,528 | 0.039796 | 0.208712 |
| Local Q4_0 | 720,425,760 | 0.133011 | 0.058696 |
| Local rebuild with official assignments | 1,003,541,280 | 0.132408 | 0.058628 |
| Official Q4_0 | 1,003,541,152 | 0.145837 | Self reference |

Each comparison used eight paired 512-token holdout chunks with the same pinned runtime. The ranking depends on which distribution serves as the reference. Q8_0 is closest to the supplied BF16 master. Q4_0 is the closest tested stock recipe to the official deployment distribution. Swapping the F16 embedding alone did little to bridge the remaining difference. The six exact-map attention and FFN probes exercise the same group edits in multiple contexts. Local Q4_0 with a Q4_K_M FFN up/gate transplant improved BF16-reference holdout KLD to 0.094886 while increasing official-reference KLD to 0.119141. This is a local trade-off in one bounded study.

Gemma's nominal Q4_K_M stock recipe produced 117 Q5_0, 14 Q8_0, 13 Q6_K, and 39 Q4_K tensors, alongside 157 F32 tensors. A width of 1,152 fails the 256-element block alignment for many K-format assignments. The pinned quantizer fell back to compatible encodings, which are reflected in the physical donor maps.

A three-prompt greedy CPU smoke exercised integer multiplication, Python string reversal, and the odd word in a list. All outputs were generated successfully and all four tested artifacts missed the multiplication answer. Q4_0 and the official artifact returned a single reversing expression. The official artifact missed the odd-word example. These are diagnostic examples with too little coverage to rank capabilities.

### Packed Qwen discovery and release

Untouched main was run from its recorded commit in a separate workspace after the feature implementation started. It converted the same packed checkpoint and stopped at the first NVFP4 requantization attempt in the default Q8_0 probe. With the new configuration, masking fully protected groups reduced startup from 11 planned samples to 6, including two reused pure measurements. The campaign completed with one curated survivor and a 703-entry reconstruction manifest verified against the exported GGUF. All 588 protected payloads matched their source fingerprints.

The survivor's selection-corpus KLD was 0.004396. Its independently paired holdout KLD was 0.005253, compared with 0.004939 for the matched frozen Q4_0 stock control at the same byte size. The holdout therefore did not confirm the apparent improvement of the released survivor. The packed reference self-comparison reported zero KLD at the log's displayed precision. Protected payloads accounted for 38.8% of full artifact bytes, 83.6% of named tensors including scales, and 69.4% of weight elements. The learned numerical opportunity was confined to the embeddings and output head in the tested search.

See the [compact observations](evidence/anchor-preservation-observations.json) for paired measurements and verified payload counts.

### Gemma end-to-end pipeline comparison

All three isolated pipeline arms completed. They used a common source, single GPU route, benchmark domains and narrow baseline shortlist. Calibration, anomaly detection and synergy detection were disabled for this comparison. The control ran the original main executable. The two configured arms used the draft implementation. The automatic four-bit arm retained only Q4_K_M from the shortlist, while the explicit arm also made Q4_0 eligible.

| Arm | Startup samples | Logged quantizer calls | Logged perplexity calls | Curated outputs |
| --- | ---: | ---: | ---: | ---: |
| Original Q8_0 | 10 | 23 | 20 | 4 |
| Automatic Q4_K_M | 9 | 10 | 11 | 1 |
| Explicit Q4_0 | 10 | 22 | 21 | 2 |

The log counts include preparation and exports when invoked within an arm. The automatic arm resumed a cached capacity probe from an interrupted start. Changing anchors changed the full execution-plan fingerprint, and each fresh plan caused native benchmark regeneration on this run. These counts establish workload differences for the logged runs. A clean timing comparison would need fresh matched plans or an execution identity scoped more narrowly to the actual numerical route.

The original Q8_0 control exported two hybrids with BF16-reference holdout KLD of 0.011646 at 914,035,360 bytes and 0.024915 at 837,208,480 bytes. Automatic family four exported the stock Q4_K_M only. Explicit Q4_0 exported stock Q4_K_M and stock Q4_0. Its three attempted interior validations missed the BF16-relative selection line. The smaller Q4_0 stock artifact nevertheless remained closer to the official distribution than every curated Q8-control artifact. The pipeline still uses native-reference evidence for production selection. The official-reference comparisons are a separate research panel.

All seven Gemma exports and the packed Qwen survivor matched their reconstruction manifests. The Gemma GGUF token tables used the same vocabulary size and matching IDs for ordinary tokens. Thirty whitespace token entries used different encodings in the old official and newly converted formats. The paired evaluator consumes the reference token IDs, and separate generation smoke observations include each artifact's own tokenizer configuration.

The LFM3 prepared-model smoke reproduced the same 287-entry default Q8_0 tensor map and the same output byte count on untouched main and the draft. Default behavior was exercised independently of the opt-in Qwen and Gemma policies.
