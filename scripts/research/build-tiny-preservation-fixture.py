"""Create a tiny Llama GGUF for the physical component preservation smoke test."""
import argparse
from pathlib import Path

import gguf
import numpy as np


def build(output: Path, scaled_nvfp4: bool = False):
    writer = gguf.GGUFWriter(output, "llama")
    writer.add_name("MagicQuant tiny Llama construction fixture")
    writer.add_block_count(1)
    writer.add_context_length(256)
    writer.add_embedding_length(256)
    writer.add_feed_forward_length(512)
    writer.add_head_count(4)
    writer.add_head_count_kv(4)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(64)
    writer.add_tokenizer_model("none")
    writer.add_vocab_size(256)
    rng = np.random.default_rng(614)
    shapes = {
        "token_embd.weight": (256, 256),
        "output.weight": (256, 256),
        "blk.0.attn_q.weight": (256, 256),
        "blk.0.attn_k.weight": (256, 256),
        "blk.0.attn_v.weight": (256, 256),
        "blk.0.attn_output.weight": (256, 256),
        "blk.0.ffn_up.weight": (512, 256),
        "blk.0.ffn_gate.weight": (512, 256),
        "blk.0.ffn_down.weight": (256, 512),
    }
    packed_names = ("blk.0.ffn_down.weight", "blk.0.ffn_up.weight") if scaled_nvfp4 else ()
    if packed_names:
        writer.add_array("general.tensor_extra.name", list(packed_names))
        writer.add_array("general.tensor_extra.prec_a4", [False, True])
    for name, shape in shapes.items():
        if name in packed_names:
            rows, width = shape
            payload = rng.integers(0, 256, (rows, width // 64, 36), dtype=np.uint8)
            payload[:, :, :4] = [39, 44, 49, 53]
            writer.add_tensor(name, payload.reshape(rows, -1), raw_dtype=gguf.GGMLQuantizationType.NVFP4)
            stem = name.removesuffix(".weight")
            writer.add_tensor(stem + ".scale", np.array([3.25], dtype=np.float32))
            writer.add_tensor(stem + ".input_scale", np.array([0.375], dtype=np.float32))
            continue
        values = rng.normal(0, 0.1, size=shape).astype(np.float32)
        packed = (values.view(np.uint32) >> 16).astype(np.uint16)
        writer.add_tensor(name, packed, raw_dtype=gguf.GGMLQuantizationType.BF16)
    for name in ("blk.0.attn_norm.weight", "blk.0.ffn_norm.weight", "output_norm.weight"):
        writer.add_tensor(name, np.ones(256, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scaled-nvfp4", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Fixture output already exists")
    build(args.output, args.scaled_nvfp4)
