"""Reverse the pinned GGUF Qwen NVFP4 layout and compare to safetensors."""
import argparse
import json
import re

import gguf
import numpy as np
import torch
from safetensors import safe_open


PROJECTIONS = {
    ("self_attn", "q_proj"): "attn_q", ("self_attn", "k_proj"): "attn_k",
    ("self_attn", "v_proj"): "attn_v", ("self_attn", "o_proj"): "attn_output",
    ("mlp", "gate_proj"): "ffn_gate", ("mlp", "up_proj"): "ffn_up",
    ("mlp", "down_proj"): "ffn_down",
}


def verify(source, target):
    tensors = {t.name: t for t in gguf.GGUFReader(target).tensors}
    counts = {"weight_tensors": 0, "weight_codes": 0, "group_scales": 0, "scalar_scales": 0}
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        for name in checkpoint.keys():
            match = re.fullmatch(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight_packed", name)
            if not match or (match[2], match[3]) not in PROJECTIONS:
                continue
            prefix = name.removesuffix(".weight_packed")
            gguf_prefix = f"blk.{match[1]}.{PROJECTIONS[match[2], match[3]]}"
            tensor = tensors[gguf_prefix + ".weight"]
            assert tensor.tensor_type.name == "NVFP4", name
            packed = checkpoint.get_tensor(name).numpy()
            raw = tensor.data.reshape(packed.shape[0], -1, 36)
            lanes = raw[..., 4:].reshape(-1, 8)
            codes = np.concatenate((lanes & 15, lanes >> 4), axis=1)
            recovered = (codes[:, ::2] | (codes[:, 1::2] << 4)).reshape(packed.shape)
            np.testing.assert_array_equal(recovered, packed, err_msg=name)
            scales = checkpoint.get_tensor(prefix + ".weight_scale").view(torch.uint8).numpy()
            np.testing.assert_array_equal(raw[..., :4].reshape(scales.shape), scales, err_msg=name)
            for src, dst in [(".weight_global_scale", ".scale"), (".input_global_scale", ".input_scale")]:
                original = (1.0 / checkpoint.get_tensor(prefix + src).float()).numpy().reshape(-1).view(np.uint32)
                encoded = tensors[gguf_prefix + dst].data.reshape(-1).view(np.uint32)
                np.testing.assert_array_equal(encoded, original, err_msg=prefix + src)
                counts["scalar_scales"] += encoded.size
            counts["weight_tensors"] += 1
            counts["weight_codes"] += packed.size * 2
            counts["group_scales"] += scales.size
    assert counts["weight_tensors"] == sum(t.tensor_type.name == "NVFP4" for t in tensors.values())
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.target), indent=2))
