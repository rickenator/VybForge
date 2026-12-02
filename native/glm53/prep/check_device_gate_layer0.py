"""Compare the frozen full-stack capture's layer 0 with the independent checkpoint oracle."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gold_decode_step as gold

IDS = [785, 1234, 4321, 111, 222, 333, 444, 555, 666, 777, 888, 999,
       1010, 1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919]
LAYERS = 45
PREFILL = 20
ROW = 4 * 4096
LOGITS = 77440


def oracle(checkpoint):
    gold.CKPT = str(checkpoint)
    weights = gold.weights()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    name = "model.language_model.embed_tokens.weight"
    state = dict(kda=None, ring_q=None, ring_k=None, ring_v=None)
    residuals = []
    with safe_open(checkpoint / index[name], framework="pt", device="cpu") as f:
        rows = f.get_slice(name)
        for token in IDS:
            embedding = rows[token : token + 1].float().numpy().astype(np.float64)
            residual, _ = gold.layer_step(np.repeat(embedding, 4, axis=0), weights, state)
            residuals.append(residual)
    return np.stack(residuals).reshape(len(IDS), ROW)


def compare(path, rank, expected):
    with path.open("rb") as f:
        header = f.readline()
        marker = f"VYB-GLM53-F64-V1 rank={rank} fixture=tp2-prefill20-decode2\n"
        if header != marker.encode():
            raise ValueError(f"{path}: wrong fixture header")
        offset = 0
        start = 0
        for phase, count in enumerate((PREFILL, 1, 1)):
            f.seek(len(header) + offset * 8)
            observed = np.frombuffer(f.read(count * ROW * 8), dtype="<f8").reshape(count, ROW)
            want = expected[start:start + count]
            error = np.sum((observed - want) ** 2) / np.sum(want ** 2)
            print(f"LAYER0_ORACLE capture={path.parent.name} rank={rank} phase={phase} "
                  f"relative_l2_squared={error:.15g}")
            offset += LAYERS * count * ROW + LOGITS
            start += count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("captures", metavar="CAPTURE_DIR", type=Path, nargs="+")
    args = parser.parse_args()
    expected = oracle(args.checkpoint)
    for capture in args.captures:
        for rank in range(2):
            compare(capture / f"rank{rank}.numeric", rank, expected)


if __name__ == "__main__":
    main()
