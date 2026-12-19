---
base_model:
  - example/Example-3B-NVFP4
  - example/Example-3B
---

# MagicQuant publication preview

Three synthetic sources

- NVFP4 (471abf459c2a61df)   · source `bac21df1a753f0aa398a189d946cac664695b8d813eb6872be95c06024d224ba` · PPL reference `reference-NVFP4` (4.000000)
- BF16 (b57d8113a7115063)   · source `b55902d6d1dd9e05b985f15afd806ccd8e70f6f1bbf6843e15dafd6a6734e1ed` · PPL reference `reference-BF16` (4.000000)
- third (17354609c6915dfa)   · source `b1e99324505bd32da0e1f85dcf5e19a09db0481e8a15f62c41eb320304a8e927` · PPL reference `reference-third` (4.000000)

KLD and PPL describe locally measured recipes against each source’s own reference. Compare within a source. Upstream links point to provider files that may use different calibration, tensor assignments or components. Their scores are unknown here.

Bands compare local weight sizes. The formats column lists actual scored tensor types in the local recipe. Neither describes the contents of an untested upstream download. Sizes are decimal GB. Scored trunk excludes the separate embedding and inactive MTP. With MTP sums their encoded trunk and MTP payloads. Total includes headers and alignment. ~ indicates an estimate for our recipe. Offload moves selected layers onto the GPU. Runtime buffers, context and host placement also affect actual VRAM.

## Available models

| Model | Size band | Scored formats | Recipe and provider | Source / KLD reference | KLD | PPL Δ % | Scored trunk | Native MTP | Engram | With MTP | Total GB |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Planned Example-3B-NVFP4-UD-A-Q4_K_M.gguf | Q4_K_M | Q4_K | UD Q4_K_M | NVFP4 / logits-NVFP4 | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |
| Planned Example-3B-NVFP4-MQ-A-Q4_K_M.gguf | Q4_K_M | Q4_K | MQ Q4_K_M | NVFP4 / logits-NVFP4 | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |
| Upstream [model-Q4_K_M.gguf](https://huggingface.co/example/provider/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model-Q4_K_M.gguf) | Q4_K_M | Q4_K | UD Q4_K_M | BF16 / logits-BF16 | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |
| Planned Example-3B-MQ-D-Q4_K_M.gguf | Q4_K_M | Q4_K | MQ Q4_K_M | BF16 / logits-BF16 | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |
| Planned Example-3B-UD-B-Q4_K_M.gguf | Q4_K_M | Q4_K | UD Q4_K_M | third / logits-third | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |
| Planned Example-3B-MQ-B-Q4_K_M.gguf | Q4_K_M | Q4_K | MQ Q4_K_M | third / logits-third | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |

## Other finalists you can rebuild

| Model | Size band | Scored formats | Recipe and provider | Source / KLD reference | KLD | PPL Δ % | Scored trunk | Native MTP | Engram | With MTP | Total GB |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Recipe only Example-3B-NVFP4-MQ-C-Q4_K_M.gguf | Q4_K_M | Q4_K | MQ Q4_K_M | NVFP4 / logits-NVFP4 | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |
| Recipe only Example-3B-MQ-E-Q4_K_M.gguf | Q4_K_M | Q4_K | MQ Q4_K_M | BF16 / logits-BF16 | 0.012000 | 2.500000 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.000 |

## Credits

- Learned recipes from [example/provider](https://huggingface.co/example/provider)
- 2106bce28cf84859a0d79178 · UD
- 419caa61856a9d28b5f5eda2 · MQ
- 692e15c604e0c74279a2d9d5 · MQ
- c9e7b62528ad98d11e6edcee · UD
- ef7b253ba900e6b0d5f48eb2 · MQ
- f64e770ea27b47448ddd047b · MQ
- ec71e9b071d01f37135b3253 · UD
- 6443966868b1342fa446a509 · MQ

## Rebuild one recipe

Use the latest MagicQuant for newer releases. For Magic Man releases through Qwen3.8-27B inclusive install version 0.1.2. Supply the matching original GGUF, calibration and configured runtime locally. Reproducing a recipe does not guarantee byte identity.
```bash
dotnet tool install --global MagicQuant
magicquant publication --index magicquant-release.json
# Local output: Example-3B-NVFP4-MQ-C-Q4_K_M.gguf
magicquant publication --index magicquant-release.json --id 692e15c604e0c74279a2d9d5 --config source.yaml --output ./clone --write
```
[MagicQuant](https://github.com/magiccodingman/MagicQuant) · [Publication guide](https://github.com/magiccodingman/MagicQuant/blob/main/docs/publication.md)
