# Publication filenames

Give a family of local files a short marker when two sources would be hard to tell apart. Edit the existing run blocks in your [publication plan](publication.md), keeping their pinned snapshot paths and hashes.

```toml
[[runs]]
label = "NVIDIA NVFP4"
filename_tag = "NVFP4"
provider = "build"

[[runs]]
label = "Original BF16"
filename_tag = ""
provider = "link"
```

A single source and larger combinations use the same blocks. An omitted or empty tag adds nothing. Start with a letter or digit and use ASCII letters, digits, dots, underscores or hyphens. For example, try `QAT` or `QAD`. Use a shared prefix without the marker.

The draft formatter selects a band using the closest configured scored size anchor. Without a comparable anchor it displays Mixed. This is a provisional size comparison pending MQH006. A tag never specifies the encoding. The last part of the filename is the band. For example, a preserved TNG recipe in the Q4_K_L band could be `Qwen4-35B-A3B-NVFP4-TNG-P-Q4_K_L.gguf`. The provider's recipe appears separately in the table.

Within each provider and band, built and recipe-only rows share an alphabetical sequence across campaigns. The draft orders by stable ID so changing scores or comparing different references never determines a letter. Letters distinguish files, not quality across different references. A single provider recipe can omit the letter. MQ uses A, B, C through Z, then AA. Tags are inserted after ranking. Use the exact filename when several entries share an encoding.

- **Build** writes the GGUF and publishes its recipe.
- **Recipe only** publishes the same name and recipe in the other finalists table. Clone by stable ID to get that filename. Switching between these two choices preserves the letters.
- **Link** points to the provider’s original files. The upstream filenames and URLs stay unchanged. Recreating a local recipe is a separate operation.
- **Exclude** omits the entry, including its recipe. Removing a participant can change the remaining letters.

Changing a tag leaves measurements and recipe IDs intact. Preview changes before writing into a fresh destination. No campaign restart is needed.
