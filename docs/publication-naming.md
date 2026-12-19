# Reading a MagicQuant filename

Take `Qwen4-35B-A3B-NVFP4-MQ-A-Q4_K_M.gguf`. The prefix identifies the model, `NVFP4` is the publisher’s optional campaign tag, `MQ` identifies a hybrid, `A` distinguishes variants, and `Q4_K_M` is the public size band. A band is a guide to encoded weight size. The tensor map tells you what was actually encoded.

## Combine two sources

Edit the existing run blocks in your [publication plan](publication.md), keeping their pinned snapshot paths and hashes. These fragments illustrate choices for two campaigns.

```toml
[[runs]]
label = "NVIDIA NVFP4"
base_model = "nvidia/Qwen4-35B-A3B-NVFP4"
filename_tag = "NVFP4"
provider = "build"

[[runs]]
label = "Original BF16"
base_model = "Qwen/Qwen4-35B-A3B"
filename_tag = ""
provider = "link"
```

One source and larger combinations use the same blocks. The tag defaults to empty. Use ASCII letters or digits first, then letters, digits, dots, underscores or hyphens. Try `MXFP4`, `QAT` or `QAD`. Keep the tag out of the common prefix. Tag edits never change the measured map, prediction family or recipe ID.

A TNG Q8_K_L recipe applied over preserved NVFP4 can land near a Q4_K_M anchor. The local name can be `Qwen4-35B-A3B-NVFP4-TNG-P-Q4_K_M.gguf`. The table keeps the original donor label and lists the local scored tensor formats. P means preserved and C means competitive. Other external examples include UD and BT. LM denotes a built-in baseline.

## How to read the band

1. Count encoded payload bytes and parameters from scored tensor shapes, excluding the named embedding component and inactive MTP. Headers, padding and download size do not set the band. Missing or inconsistent dimensions yield Mixed. No model files are opened for classification.
2. Conventional provider or built-in recipes on a BF16-dominant source keep their conventional labels. The source profile uses the largest aggregate native payload by format after exclusions. IQ labels require IQ tensor evidence. A size alone never selects an IQ codec.
3. For the other rows, compare against conventional Q anchors from all supplied BF16 sources with the same scored parameter count. Select the closest within one effective bit per weight. Exact ties favor smaller payload, then ordinal label. If no comparable local anchor is close enough, try the shared configured anchors. Supply scored decimal GB in `[runs.anchors]`, for example `Q4_K_M = 18.45`. Use only comparable scored sizes. Pinned external metadata may inform those numbers manually. No repository is fetched.
4. Otherwise divide eight times the scored bytes by the scored parameter count. A retained NVFP4 profile enables the shared native Q4 size class from 3.5 inclusive to 5.5 exclusive for that parameter count. Other values round to the nearest integer with half steps up. Use generic Q2 through Q8, or Mixed outside the range. These boundaries are display policy, never discovery cutoffs. See the CLI preview for the rationale.

Built and recipe-only entries share one alphabetical sequence per provider, preservation policy and band. Stable IDs determine letter order across runs. A single provider recipe can omit the letter. MQ uses A through Z, then AA. Tags are inserted after ranking. Letters carry no quality comparison between references. Colliding or overlong final names are rejected before writing.

- **Build** writes the GGUF and publishes its recipe.
- **Recipe only** publishes the same name and recipe in the other finalists table. Clone by stable ID to get that filename. Switching between these two choices preserves the letters.
- **Link** points to the provider’s original files, including all known shards. Upstream paths and URLs stay unchanged. Recreating a local recipe is a separate operation.
- **Exclude** omits the entire entry. Removing a participant can change remaining letters.

Earlier releases may use suffixes like `MQ-Q6_K_1`. Keep those filenames when referring to historical files. For Magic Man releases through Qwen3.8-27B inclusive, use MagicQuant 0.1.2. For newer releases use the latest package.

## Pick an exact file

The [GGUF convention](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) puts encoding near the end, before optional type and shard details. A split file may end in `-Q4_K_M-00001-of-00002.gguf`. Obtain every shard together. Alphabetic tags and size aliases are publication conventions. Automatic recognition by every client is unverified.

For a single-file variant, replace the example repository and revision below. [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) accepts exact filenames and revisions. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md) can open an exact local path. A quant shortcut may select another file in the same band. [LM Studio](https://lmstudio.ai/docs/cli/local-models/import) can preview importing a specific local file. Its default import moves the file, so choose an explicit copy or link mode if the original must stay in place.

```bash
file=Qwen4-35B-A3B-NVFP4-MQ-A-Q4_K_M.gguf
hf download OWNER/REPO "$file" --revision COMMIT --local-dir ./models
llama-cli -m "./models/$file"
lms import "./models/$file" --dry-run
```

These are usage examples from documentation. Client loading was outside the CPU-only fixture review.

Combined publication orders variants by source, exact map, header and candidate key, using input order for exact ties. Cosmetic campaign labels do not drive ranking. The optional top-level TOML flag `share_equivalent_builds` lets physically equivalent local builds in different runs share the first filename in alphabetical order while retaining separate recipe IDs. Use distinct tags or leave the option off to keep separate filenames.
