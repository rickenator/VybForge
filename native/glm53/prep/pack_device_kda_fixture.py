"""Pack the independent layer-0 oracle for the native Vyb device verifier."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gold_decode_step as gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gold.CKPT = str(args.checkpoint)
    meta = json.loads((args.oracle / "gold_decode.json").read_text())
    token_ids = [row["token"] for row in meta["decode"]]
    if len(token_ids) != 2:
        raise ValueError("expected two consecutive decode rows")

    prefix = "model.language_model.layers.0."
    fn, base, scale, norm = [
        gold.read(prefix + name)
        for name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "input_layernorm.weight")
    ]
    for step, embedding in enumerate(gold.embed_rows(token_ids)):
        streams = np.repeat(embedding[None, None, :], 4, axis=1)
        _, _, collapsed, _ = gold.hc_ref.mix(streams, fn, base, scale, 1e-5)
        hidden = gold.layer0_ref.rms_weight(collapsed[0], norm)
        if step == 0:
            np.testing.assert_array_equal(hidden, np.load(args.oracle / "gold_dec_step0_h.npy").ravel())
        attention = np.load(args.oracle / f"gold_dec_step{step}_attn.npy").ravel()
        np.concatenate((hidden, attention)).astype("<f8").tofile(args.output / f"row{step}.bin")
        expected = np.load(args.oracle / f"gold_dec_step{step}_streams2.npy").ravel()
        np.concatenate((streams.ravel(), expected)).astype("<f8").tofile(args.output / f"layer{step}.bin")

    names = ("gold_dec_state_kda_start.bin", "gold_dec_ring_q.bin", "gold_dec_ring_k.bin", "gold_dec_ring_v.bin")
    with (args.output / "start.bin").open("wb") as out:
        for name in names:
            out.write((args.oracle / name).read_bytes())


if __name__ == "__main__":
    main()
