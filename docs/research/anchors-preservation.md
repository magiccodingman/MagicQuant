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
