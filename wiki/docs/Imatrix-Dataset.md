A general breakdown of the dataset MagicQuant uses as a standard is the combination of what follows:

|Dataset|General Area|% of 1.5M Tokens|
|---|---|---|
|fineweb_general|General web text|25.00%|
|fineweb_edu|Educational / academic content|24.00%|
|wikipedia_en|Encyclopedic knowledge|15.00%|
|github_code|Source code / programming|10.00%|
|finemath|Advanced mathematics|9.00%|
|openwebmath|General mathematical content|5.00%|
|mc4_es|Spanish multilingual web text|3.00%|
|mc4_fr|French multilingual web text|2.00%|
|mc4_de|German multilingual web text|2.00%|
|mc4_pt|Portuguese multilingual web text|2.00%|
|mc4_ja|Japanese multilingual web text|1.00%|
|mc4_zh|Chinese multilingual web text|1.00%|
|mc4_ko|Korean multilingual web text|1.00%|

## Calibration after qualifying a component

An imatrix samples activation statistics used by quantization. A host-mapped component can still change model activations downstream. In the pinned Qwen4 runtime, ordinary imatrix collection observes matrix multiplications, including indirect MoE multiplications. It does not directly sample the Engram lookup table through its row-read operation.

If authoritative BF16 Engram is retained exactly and the calibration protocol and source remain identical, a component representation change creates no new reason to rebuild the matrix. A different selected payload calls for paired calibration evidence. Use matched high-precision trunks and ordered calibration tokens, compare coverage and per-tensor activation changes, then build identical mutable tensor maps with each matrix while freezing the selected payload. Evaluate on held-out General, Code and Math, using explicit absolute and normalized references. Keep the prior matrix available until the comparison justifies a decision. [Component qualification methodology](../qualified-components.md).
