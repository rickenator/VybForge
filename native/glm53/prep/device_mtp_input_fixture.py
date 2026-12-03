"""Build the independent FP64 fixture for the paired resident MTP input probe."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


def rms_norm(row, weight):
    return row * (1.0 / np.sqrt(np.mean(row * row) + 1e-5)) * weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    names = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    trunk = "model.language_model."
    draft = trunk + "layers.45."

    def read(name, take_first_row=False):
        with (args.checkpoint / names[name]).open("rb") as checkpoint:
            size = struct.unpack("<Q", checkpoint.read(8))[0]
            spec = json.loads(checkpoint.read(size))[name]
            if spec["dtype"] != "BF16":
                raise ValueError(f"{name} must be BF16")
            first, last = spec["data_offsets"]
            shape = spec["shape"]
            if take_first_row:
                shape = shape[1:]
                last = first + 2 * int(np.prod(shape))
            checkpoint.seek(8 + size + first)
            words = np.frombuffer(checkpoint.read(last - first), dtype="<u2")
            floats = (words.astype("<u4") << 16).view("<f4")
            return floats.astype(np.float64).reshape(shape)

    with args.capture.open("rb") as capture:
        if capture.readline() != b"VYB-GLM53-F64-V1 rank=0 fixture=tp2-prefill20-decode2\n":
            raise ValueError("expected the canonical rank-0 prefill and decode fixture")
        capture.seek((45 * 20 - 1) * 4 * 4096 * 8, 1)
        raw = capture.read(4 * 4096 * 8)
    rows = np.frombuffer(raw, dtype="<f8").reshape(4, 4096)
    hidden = rms_norm(rows.mean(axis=0), read(trunk + "norm.weight"))
    # Use the actual checkpoint token-zero embedding and stage that one row.
    embedding = read(trunk + "embed_tokens.weight", take_first_row=True)
    e = rms_norm(embedding, read(draft + "enorm.weight"))
    h = rms_norm(hidden, read(draft + "hnorm.weight"))
    expected = read(draft + "eh_proj.weight") @ np.concatenate([e, h])
    # At draft position zero the probability of the only cache entry
    # is 1. Use an explicit value projection as an independent oracle.
    attn = draft + "self_attn."
    query_input = rms_norm(expected, read(draft + "input_layernorm.weight"))
    latent = rms_norm(read(attn + "kv_a_proj_with_mqa.weight") @ query_input,
                      read(attn + "kv_a_layernorm.weight"))
    heads = 64
    value_width = 256
    kv_b = read(attn + "kv_b_proj.weight").reshape(heads, 2 * value_width, 512)
    value = (kv_b[:, value_width:, :] @ latent).reshape(heads * value_width)
    residual = expected + read(attn + "o_proj.weight") @ value
    post = rms_norm(residual, read(draft + "post_attention_layernorm.weight"))
    bf16 = (embedding.astype("<f4").view("<u4") >> 16).astype("<u2")
    args.fixture.write_bytes(
        hidden.astype("<f8").tobytes() + bf16.tobytes() + struct.pack("<q", 0)
        + expected.astype("<f8").tobytes() + residual.astype("<f8").tobytes() + post.astype("<f8").tobytes()
    )


if __name__ == "__main__":
    main()
