"""Create an independent layer-zero fixture from the pinned BF16 draft."""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


def load_weights(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as checkpoint:
        header_size = struct.unpack("<Q", checkpoint.read(8))[0]
        header = json.loads(checkpoint.read(header_size))
        data_start = 8 + header_size
        weights = {}
        for name, entry in header.items():
            if not name.startswith("layers.0."):
                continue
            assert entry["dtype"] == "BF16"
            start, end = entry["data_offsets"]
            checkpoint.seek(data_start + start)
            words = np.frombuffer(checkpoint.read(end - start), dtype="<u2")
            values = (words.astype("uint32") << 16).view("float32")
            weights[name.removeprefix("layers.0.")] = values.reshape(entry["shape"]).astype("float64")
        return weights


def rms(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return x * weight / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def rotate(x: np.ndarray, norm: np.ndarray, positions: np.ndarray) -> np.ndarray:
    x = rms(x.reshape(x.shape[0], -1, 128), norm)
    omega = 10000.0 ** (-np.arange(64) / 64)
    angles = positions[:, None, None] * omega[None, None, :]
    first, second = np.split(x, 2, axis=-1)
    return np.concatenate(
        (first * np.cos(angles) - second * np.sin(angles),
         first * np.sin(angles) + second * np.cos(angles)),
        axis=-1,
    )


def make_fixture(weights: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    context = 0.1 * np.sin(np.arange(4 * 4096).reshape(4, 4096) / 61)
    hidden = 0.1 * np.cos(np.arange(8 * 4096).reshape(8, 4096) / 67)
    kept = 3

    def coefficients(x: np.ndarray, name: str) -> np.ndarray:
        return (x @ weights[f"{name}.kernel_projection.weight"].T).reshape(-1, 2, 2, 256)

    def convolve(x: np.ndarray, coeffs: np.ndarray, name: str, side: int) -> np.ndarray:
        kernels = weights[f"{name}.base_kernel"][side] + np.repeat(coeffs[:, side], 16, axis=-1)
        output = kernels[:, 0] * x
        output[1:] += kernels[1:, 1] * x[:-1]
        return output

    normed = rms(hidden, weights["input_layernorm.weight"])
    attn_coeffs = coefficients(normed, "attention_conv")
    attention_input = convolve(normed, attn_coeffs, "attention_conv", 0)
    query = rotate(attention_input @ weights["self_attn.q_proj.weight"].T,
                   weights["self_attn.q_norm.weight"], np.arange(kept, kept + 8))
    key_rows = np.concatenate((context[:kept], attention_input))
    key = rotate(key_rows @ weights["self_attn.k_proj.weight"].T,
                 weights["self_attn.k_norm.weight"], np.arange(kept + 8))
    value = (key_rows @ weights["self_attn.v_proj.weight"].T).reshape(kept + 8, 8, 128)
    groups = np.arange(32) // 4
    scores = np.einsum("qhd,khd->qhk", query, key[:, groups]) / math.sqrt(128)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    attended = np.einsum("qhk,khd->qhd", probs, value[:, groups]).reshape(8, 4096)
    projected = attended @ weights["self_attn.o_proj.weight"].T
    residual = hidden + convolve(projected, attn_coeffs, "attention_conv", 1)

    normed = rms(residual, weights["post_attention_layernorm.weight"])
    mlp_coeffs = coefficients(normed, "mlp_conv")
    mlp_input = convolve(normed, mlp_coeffs, "mlp_conv", 0)
    gate = mlp_input @ weights["mlp.gate_proj.weight"].T
    up = mlp_input @ weights["mlp.up_proj.weight"].T
    activated = gate / (1 + np.exp(-gate)) * up
    down = activated @ weights["mlp.down_proj.weight"].T
    result = residual + convolve(down, mlp_coeffs, "mlp_conv", 1)
    return hidden, context, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    with args.fixture.open("wb") as output:
        for array in make_fixture(load_weights(args.checkpoint)):
            output.write(array.astype("<f8").tobytes())


if __name__ == "__main__":
    main()
