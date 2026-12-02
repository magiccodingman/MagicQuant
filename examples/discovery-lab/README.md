# Adapting the experiment template

Read the [discovery lab protocol](../../docs/discovery-lab.md) before using `spec.template.json`. It is a design template, not a runnable measured example: its digest placeholders are intentionally invalid.

Copy it into a dedicated campaign directory and set:

- Real incumbent and donor `FileName` values from one compatible clone manifest.
- Tensor-name patterns that exist in that model. These example dense-model patterns are not universal and are not regular expressions.
- Storage ceilings meaningful for your model and decided before inspecting outcomes.
- SHA-256 digests of actual source weights, tools, tokenizer, frozen chunks, and native references, plus all quantizer options. Replace `imatrix_sha256: null` with the actual digest if calibration is used.
- Three disjoint prepared data partitions and their actual numerical execution policy. A claimed `32768`-token budget must be enforced and counted by the evaluation runner; the default C# corpus preparation uses an approximation.

The example has three dimensions and three states, capped at 27 factorial cells. Duplicate exact maps may reduce the number of builds. Preserve `plan.json`, build/evaluation evidence and each attempt's status. Generated manifests contain no inherited donor quality labels.
