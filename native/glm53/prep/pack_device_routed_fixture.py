"""Pack the existing layer-3 decode oracle for the paired device-layer gate."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.oracle / "gold_l3decode.json").read_text())
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    legacy = {}
    with (args.oracle / "l3dec_vyb.txt").open() as trace:
        for line in trace:
            tag, *values = line.split()
            if tag in ("s0s2", "s1s2"):
                legacy[tag] = np.asarray(values, dtype=np.float64) / 2**40
    name = "model.language_model.embed_tokens.weight"
    with safe_open(args.checkpoint / index["weight_map"][name], framework="pt", device="cpu") as checkpoint:
        embeddings = checkpoint.get_slice(name)
        with (args.output / "layer3.bin").open("wb") as out:
            for step, token in enumerate(meta["tids"]):
                source = np.tile(embeddings[token:token + 1].float().numpy().ravel(), 4)
                target = np.load(args.oracle / f"gold_l3dec_step{step}_streams2.npy").ravel()
                attention = np.load(args.oracle / f"gold_l3dec_step{step}_attn.npy").ravel()
                np.concatenate((source, target, attention, legacy[f"s{step}s2"])).astype("<f8").tofile(out)
    for label in ("ckv", "ik", "igsc"):
        file = f"gold_l3dec_{label}.bin"
        copyfile(args.oracle / file, args.output / file)


if __name__ == "__main__":
    main()
