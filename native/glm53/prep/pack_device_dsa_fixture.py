"""Create a five-row DSA attention oracle with expanded K/V and causal masking."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gold_decode_step as gold


def rms(rows, weight):
    return rows / np.sqrt(np.mean(rows * rows, axis=1, keepdims=True) + 1e-5) * weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    gold.CKPT = str(args.checkpoint)
    prefix = "model.language_model.layers.3.self_attn."
    inputs = np.random.default_rng(53).uniform(-0.25, 0.25, size=(5, 4096))
    q_a = rms(inputs @ gold.read(prefix + "q_a_proj.weight").T,
              gold.read(prefix + "q_a_layernorm.weight"))
    q = (q_a @ gold.read(prefix + "q_b_proj.weight").T).reshape(5, 64, 256)
    latents = rms(inputs @ gold.read(prefix + "kv_a_proj_with_mqa.weight").T,
                  gold.read(prefix + "kv_a_layernorm.weight"))
    kv = (latents @ gold.read(prefix + "kv_b_proj.weight").T).reshape(5, 64, 512)
    # The first complete four-row pool and its remaining tail are both
    # eligible at this context length with finite checkpoint projections.
    output_weight = gold.read(prefix + "o_proj.weight")
    outputs = []
    for row in range(len(inputs)):
        keys, values = kv[:row + 1, :, :256], kv[:row + 1, :, 256:]
        score = np.einsum("hd,shd->hs", q[row], keys) / 16
        probability = np.exp(score - score.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        attended = np.einsum("hs,shd->hd", probability, values)
        outputs.append(output_weight @ attended.ravel())
    np.concatenate((inputs, outputs), axis=1).astype("<f8").tofile(args.output)


if __name__ == "__main__":
    main()
