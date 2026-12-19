# Save a selection and decide what to publish later

The last screen answers two different questions. Which candidates survived discovery? Which files do you want on disk today? You can keep the answer to the first question even if the answer to the second is “none.”

MagicQuant saves the curated choices and unspaced alternatives before approval under `<model>/MagicQuant/Selections/<campaign>/latest.selection.json`. A same-directory atomic rename promotes the completed snapshot. Your plan stores its own small metadata copy under `.selection-pins` and checks its digest. A subsequent run can replace latest without changing a plan. Keep the inventory, authoritative weights, retained headers, calibration and benchmark records. A snapshot does not contain weights.

Ordinary export and clone use a model-write preview. Type `write` to approve. In survivor selection use `back` to change the set. Cancel to leave the snapshot alone. Redirected input needs the explicit `--approve-writes` flag. Back retains edits by candidate identity. Legacy cloning requires an empty destination or only the exact requested GGUFs with reuse enabled. Unverified collisions are refused. Ordinary export leaves unselected GGUFs and unrelated files alone. Use a dedicated destination. Use the publication workflow for independent per-source decisions and to avoid running discovery again.

## Review the example without model files

After the package containing this feature is released, install the latest MagicQuant. For Magic Man Hugging Face releases through **Qwen3.8-27B inclusive**, install **0.1.2** and follow the instructions with that release. The new index is independent of legacy public manifests.

```sh
dotnet tool install --global MagicQuant
magicquant publication --plan docs/examples/publication/sample.toml
```

Before release, use `dotnet run -c Release --project src/MagicQuant -- publication --plan docs/examples/publication/sample.toml` from the checkout. The [example plan](examples/publication/sample.toml) and [preview card](examples/publication/preview.md) use tiny synthetic recipes with deliberately colliding names. They have no physical payloads. A missing inventory warning for a planned build is expected.

## Recover a completed older selection

Work from the matching campaign YAML and its original model directory. Use a distinct campaign ID and a **new** snapshot path. The frontier is in the output folder under `magicquant-manifest`. For an incremental campaign, also supply the final completed stage JSON from `magicquant-manifest/increments`. Without a stage you recover the control frontier only. Do not combine files from different runs.

```sh
magicquant publication --recover bf16/magicquant-manifest/magicquant.measured-frontier.json --config bf16.yaml --campaign bf16 --save bf16.selection.json
magicquant publication --recover nv/magicquant-manifest/magicquant.measured-frontier.json --stage nv/magicquant-manifest/increments/REPLACE-A4.json --config nv.yaml --campaign nv --save nv.selection.json
magicquant publication --list .
```

The reader uses the observation IDs in the frontier to find matching benchmark metadata. It reads recipe and source directories through read-only SQLite. No CLI approval, original model export, GPU or benchmark is needed. Missing evidence is reported per row. Keep a partial snapshot for inspection. An unknown metric remains unknown. Inspect the exact source, reference and provider revision before accepting an old result. If an effective map is absent, restore the matching metadata or explicitly exclude that row. A display name cannot substitute for tensor evidence.

## Build a plan

```sh
magicquant publication --runs nv.selection.json,bf16.selection.json --plan release.toml --output ./release
magicquant publication --plan release.toml --edit
magicquant publication --plan release.toml --preview-card review.md
```

One snapshot works too. For interactive campaign selection, use `magicquant publication --list . --edit --save release.toml --output ./release` and enter the campaign IDs. Edit the generated TOML for title, heading, filename prefix, repository (owner/repo), additional metadata, credits, and each source label and link. Snapshot paths resolve relative to the TOML. Keep the output absolute. Keep each source's reference separate. KLD against a BF16 control does not rank a recipe against an NVFP4 control.

For this example, choose `default = "build"` and `provider = "build"` in the NVFP4 run. Choose `default = "build"` and `provider = "link"` for BF16. These are owner choices. MagicQuant does not choose them from a model name or a score. A direct provider link requires a pure recipe, a pinned provider file and no competitive changes. Inspect the preserved components. The upstream artifact may use a different imatrix, embedding or other assignments. The displayed metrics belong to the **local** reconstruction. If no direct counterpart exists, choose build or recipe.

The stable ID in the preview is independent of filenames. At the edit prompt type the ID and one of the actions below, then `save`. Use `back` to discard unsaved edits.

| Action | Result |
|---|---|
| build | Write the selected GGUF locally from retained graph payloads |
| link | Give the actual pinned upstream URL and keep the local recipe |
| recipe | Include only the recipe and metrics in the omitted finalists section |
| exclude | Omit the row completely |

Unspaced alternatives start as recipes. Use `[actions]` for exceptions. Preview counts model bytes in decimal GB. It includes an embedded component once for every file that contains it. A verified existing output can be reused. Replacements need temporary space for the new file. Leave room for metadata and scratch. A size band describes a comparable scored weight footprint. It is not a promise that every tensor uses one codec.

## Write and inspect

```sh
magicquant publication --plan release.toml --write
magicquant publication --index ./release/magicquant-release.json
magicquant publication --index ./release/magicquant-release.json --id REPLACE_ID
magicquant publication --index ./release/magicquant-release.json --id REPLACE_ID --config source.yaml --output ./clone --write
```

Use `--write --approve-writes` only after reviewing the same plan for unattended execution. This writes local files. Upload is separate. Use only the files in the committed index’s `Distribution` list. Map the indexed `Card` to root `README.md` when distributing. Never upload the working directory recursively. The index records actual output hashes and lengths only for builds. Keep private campaign YAML, plans, snapshot pins and local working files out of public repositories.

A public Hugging Face `owner/repo` can replace the index path. Listing retrieves index metadata. Specifying one ID retrieves that recipe and checks its digest. Use a local YAML with an initialized runtime, `source.gguf_path`, matching source weights and, when required, `imatrix.required_existing_path` and `imatrix.required_existing_sha256`. A local retained graph can avoid encoding. Otherwise the exact-map builder needs a compatible llama.cpp quantizer. The user supplies the dependencies. No unrelated GGUF is fetched. Re-encoding a recipe can change file bytes. Only the original measured payload has the recorded score.

## Name each campaign

See the [publication naming guide](publication-naming.md). In `publication --plan release.toml --edit`, type `tag 1 NVFP4` and `tag 2 -`, then `save`. Each command updates the preview. The number is the run position displayed in this editor. The tag is saved with that run. The [sample plan](examples/publication/sample.toml) and [preview](examples/publication/preview.md) demonstrate tagged and untagged sources together.

## Which models does the release come from?

The starter copies each campaign’s `readme.frontmatter.base_model` from the saved or recovered snapshot. Override `base_model` in each TOML run or enter `base 1 Qwen/Qwen4-35B-A3B` and `base 2 nvidia/Qwen4-35B-A3B-NVFP4` in the editor. Use `base 2 -` to clear a value. Multiple ancestors for one run can be entered as comma-separated IDs. Check the preview before saving. Missing source IDs stay unspecified.

[Hugging Face model card metadata](https://huggingface.co/docs/hub/model-cards) goes above the title. Every contributing run, including one represented only by a link or a recipe, contributes its declared ancestors once, in plan order. Excluded runs and learned providers do not add ancestors. For example, with BF16 followed by NVFP4 the card begins with

```yaml
---
base_model:
  - Qwen/Qwen4-35B-A3B
  - nvidia/Qwen4-35B-A3B-NVFP4
---
```

These IDs are publication credits. The source digest in the manifest still controls cloning. The [sample card](examples/publication/preview.md) uses fictitious repositories and tiny fixtures that round to 0.000 GB.

## Browse measured alternatives

At final approval type `all` for the measured frontier or `compact` to return. Extra rows start disabled. Type `cap 27` to find the lowest measured KLD up to 27 decimal GB excluding Engram, including MTP and file overhead. Use `cap 17 trunk` for scored tensor payload alone or `cap 70 total` for serialized size. Toggle a row number to select it. The snapshot retains alternatives for recipe-only publication.

For a pinned publication plan, run `magicquant publication --plan release.toml --cap-gb 27 --basis main`. Compare results per source. Exact integer bytes determine eligibility, including when screen rounding makes a candidate look small enough. Set the returned ID to `recipe` to retain it without a GGUF. These caps do not predict VRAM.

## Reading evidence and replacing releases

Use the original matching calibration pin and retained benchmark metadata. Recovery reads local General results, the read-only registration database where available, and selected recipe records. It handles both older incremental stages and parent-relative stages with embedded map observations. An identifier alone cannot establish a measurement. An unresolved measurement displays no KLD or PPL delta and cannot win a cap query. A projected deployment size is separate from the size that was evaluated. Predictions never fill missing scores. Existing saved selections remain readable. For legacy recovered selections, repeat metadata recovery from the original evidence to apply the stronger checks.

Only a matching acquisition record can supply a historical upstream revision. Ambiguous or missing pins can still receive credit. Choose recipe or build instead of link. Unknown header metadata is different from a verified graph without an override. Recover the bound receipt before exact publication, or explicitly choose recipe replay and review the warning about fresh metadata. A recipe preserves assignments and does not guarantee identical serialized bytes. Unclassified component sizes appear as dashes and do not create scored size bands.

For overlapping runs, inspect equivalent groups in preview. Put `share_equivalent_builds = true` above the first TOML table to request one physical name for eligible local builds. Default false preserves separate names. The source, exact ordered tensor payload map, header contract, encoder, tag, band and provider presentation must agree. Each row keeps its own reference, authorship and recipe. Distinct tags always stay distinct.

The release writer serializes updates per destination. It writes generation-specific recipes and a model card, then atomically replaces the index. It reuses verified GGUFs and refuses incompatible files at the requested names. Choose a new prefix or directory on conflict. Older generations and uncommitted files can remain locally. Only the current index defines distribution. The root README is a convenience copy. Restore it from the indexed card if interrupted after commit. Keep unrelated files and build proofs private. Cancel before approval to leave the destination untouched.

### Review a completed carrier campaign

Use the original configuration, measured control, matching combined receipt and original campaign ID. Pick a new snapshot path. This path goes straight to final selection using retained evidence.

```sh
dotnet MagicQuant.dll publication --config campaign.yaml --campaign "$campaign_id" \
  --recover magicquant.measured-frontier.json --stage "$combined_receipt" \
  --replay --review --save corrected.selection.json
```

The replay combines all control observations with all additions. It uses the same observation and source checks as historical recovery. Unresolved rows cannot win. Omit both new flags for partial historical recovery. The new snapshot preserves the union of the two eligible frontiers. Keep the original observations and receipts for research, including dominated rows and the native reference.

In the dual view, type `trunk` for scored tensor bytes or `main` for deployment bytes including MTP and serialization overhead, minus the separate component (the entire file if none). Quality is the same measured score on both axes. MTP size differences do not measure MTP quality. Type `all` to see every minimum on the active axis, `compact` for defaults plus manual choices, or `cap 20 main` for the best measured fit in decimal GB. A bare cap uses the active basis here. Row numbers stay fixed. Switching axes changes defaults and keeps explicit toggles, including off-axis choices marked +. Back preserves edits. Both compressed endpoints are reserved. Interior anchors stay fixed and use the configured neighbor fraction of the smaller of the global span and the lower candidate's size.

In replay, `ready` previews the selection count. Enter goes back and `save` writes just the choices. Use the resulting snapshot with the normal publication plan to choose filenames, campaign tags and build, link, recipe or exclude actions separately. No output approval is implied.

Combined README tables mark KLD and PPL delta with an asterisk. The note maps campaign labels and optional local filename tags to the original references. A shared corpus and evaluator are stated only when retained measurement identities agree. Upstream links keep their original names.

## Stream a publication to Hugging Face

Use this when all the models together exceed free disk space. The default stays local and needs no Hub client. Streaming uses the same plan for a single selection or multiple campaigns. Choose a fresh output directory. Keep your snapshots and their pinned inputs accessible.

At the top of your plan, before the run tables, set the following keys. Replace the existing repository line.

```toml
repository = "owner/model"
upload_mode = "stream"
hub_target = "new-private"
```

| Setting | Effect |
| --- | --- |
| local | Build locally with the usual approval |
| keep | Build and upload, keeping local GGUFs |
| stream | Build one at a time and release verified job files |
| new-private / new-public | Create a new repository after approval. Never adopt an existing name automatically |
| existing | Use an existing model repository with write access. Its visibility stays unchanged |

Alternatively run `magicquant publication --plan release.toml --edit`, type `stream owner/model new-private`, then `save`. Use `keep owner/model existing` to retain files or `local` to turn off upload. The CLI lists file estimates, the largest planned model and available space. Allow room for that model, scratch, caches, metadata, and retained files. Keep mode needs the aggregate space. Unknown sizes are not a guarantee of fit.

### Review without uploading

```sh
magicquant publication --plan release.toml --prepare
```

Open the printed preview folder under `.magicquant-preview`. It contains README.md, the planned release index and per-recipe manifests. No authentication, model build or remote operation occurs. Planned rows use projected sizes. Adjust the plan and repeat if needed. The final generation uses actual build hashes, lengths and download links. Preview files are review copies. Editing those files does not change the plan. Calibration inputs, private journals, local paths and arbitrary files in the output folder are outside the upload list.

### Set up the optional client

Use a current Python environment with huggingface_hub 2.8 or newer and hf_xet enabled. On Linux you can use the following commands.

```sh
python3 -m venv .hf-publish
.hf-publish/bin/python -m pip install -U 'huggingface_hub>=2.8' hf-xet
export MQ_HF_PYTHON="$PWD/.hf-publish/bin/python"
.hf-publish/bin/hf auth login
.hf-publish/bin/hf auth whoami
```

Use the ordinary Hugging Face login or existing credentials with write access. Keep tokens out of the plan. The client uses python3 by default (python on Windows). Set MQ_HF_PYTHON to use a particular interpreter. An existing HF_XET_CACHE is respected, otherwise the Xet cache goes under the output directory. See [Hub uploads](https://huggingface.co/docs/huggingface_hub/en/guides/upload) and [chunk deduplication](https://huggingface.co/docs/hub/xet/deduplication). Uploading uses the Xet folder pipeline restricted to one exact name. It still reads local data. Shared chunks can reduce network traffic. Actual savings vary.

### Approve, publish and resume

Run `magicquant publication --plan release.toml --write` only when ready. Review the printed metadata location, login and target. Type `publish owner/model` with your actual repository name. Back returns to editing. Enter cancels. Local --approve-writes cannot authorize an upload.

A temporary branch holds the models. **Repository readers can see that branch**, including in public repositories. Prefer new-private for a first run. For each unique build, MagicQuant verifies the committed path, length and full SHA-256 at the returned revision and atomically journals success before releasing its own temporary file. Existing compatible local outputs stay untouched. Links and recipe-only rows need no model uploads. Exclusions never enter the distribution. Finalization copies large objects by pinned revision and commits the indexed metadata and models together on main. Same-name files are updated. Unrelated and obsolete remote files and the staging branch remain. Choose a fresh repository if previous contents must not be visible.

On interruption, retain the output directory including hidden files and rerun the same command with the unchanged plan. The journal identifies the target, baseline revision, branch and completed files. Missing confirmations leave local builds for retry. Already committed files are checked via remote metadata. If uploads or the final commit fail, do not delete the staging branch. If main changed independently, inspect the conflict before proceeding. If creation succeeded but the process died before the first journal write, verify the new repository and explicitly choose existing. Interrupted construction without a complete receipt may need manual cleanup. Changes to a journaled plan require a separate output directory.

## Read the Quantization Frontier

Run `magicquant publication --plan release.toml --prepare` for an offline preview. Open the root README beside its `assets/` folder. The charts follow the available models table. The local and streamed release indexes include the PNG digests. Distribute the indexed card as the root README and preserve relative asset paths.

- Look left for smaller deployment sizes and down for closer agreement with the original model. Sizes include serialization and MTP when present. Engram is subtracted for Engram models. These are decimal GB, not measured VRAM.
- Outlined symbols show the original provider frontier, including llama.cpp. Green circles highlight MagicQuant discoveries on the combined frontier. Small markers show other measurements. A provider point can remain outlined after a discovery beats it. Points can coincide. Each panel has its own scale. A log label means equal steps represent ratios.
- Read each source and reference separately. An external point measures a local reproduction of provider assignments subject to the source's protections. It does not certify the provider download. Family headings group nominal recipes and size-equivalent discoveries. Mixed covers recipes without a suitable size band.
- Compact selection and build, link, recipe or exclude choices only control distribution. Even a fully excluded campaign can contribute benchmark points. Excluding a file does not hide its results. The campaign's existing one-bit setting applies at capture.

For older snapshots without a measured archive, follow [historical recovery](#recover-a-completed-older-selection) and generate a fresh plan. Supply a comma-separated list such as `--stage A4.json,follow-up.json` for compatible incremental receipts. The first stage defines the ordinary selection, while all contribute evidence. Completed replay recomputes the frontiers from the union. Retain the original snapshots. No discovery or scoring is needed. Without compatible measurements the card omits the chart rather than presenting a finalist subset as a complete comparison.

## Keep the model card consistent

Discovery, cloning and publication use the same README template for the title, introduction, support, provider guidance and release metadata. Publication uses the release index for rebuilding. A combined table marks fidelity with an asterisk and identifies the source for each tag below the table. Choose distinct campaign tags when comparing references. Details and exact recipe links are in the expandable release metadata.

The following optional top-level plan settings also work with older snapshots that only saved base model IDs. Use the license and tags appropriate to your sources.

```toml
heading = "MagicQuant Hybrids - Example-35B-A3B"
license = "apache-2.0"
tags = ["gguf", "magicquant", "mixture-of-experts"]
```

Without overrides, new snapshots supply the original tags, a shared license when all included sources agree, and the title override for a single source. An empty display prefix shows just the tag and recipe suffix. Display settings leave filenames, upstream URLs and evidence unchanged. Preview sizes are estimates. Built models link to their actual files.

In preview and publication, model labels link directly to GGUF downloads. Set `repository` to the intended Hub ID for absolute links. Otherwise hosted downloads use the repository-relative resolve path. Preview links to future builds work once the files are published. Linked provider models keep their pinned revision and show a download for every shard. Download all numbered parts. Recipe-only labels open manifests instead.
