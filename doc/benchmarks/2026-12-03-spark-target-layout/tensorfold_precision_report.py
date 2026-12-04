#!/usr/bin/env python3
"""Summarize the isolated TensorFold control using its own server clock."""

import argparse
import json
from pathlib import Path
from statistics import median


def report(root: Path) -> None:
    for workload, context in (("code", 60), ("math", 82)):
        output_hashes = set()
        warm_rates = []
        fresh_rates = []
        for trial in range(1, 4):
            receipt = json.loads((root / f"{workload}-{trial}.json").read_text())
            usage = receipt["usage"]
            timing = receipt["tensorfold"]
            tokens = usage["completion_tokens"]
            decode = timing["decode_s"]
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            assert usage["prompt_tokens"] == context and tokens == 160 and 0 <= cached <= context
            assert receipt["choices"][0]["finish_reason"] == "length"
            assert timing["rounds"] > 0 and decode > 0
            rate = tokens / decode
            (warm_rates if cached else fresh_rates).append(rate)
            output_hashes.add(timing["token_sha"])
            stages = timing["stages_ms"]
            rounds = timing["rounds"]
            print(
                f"{workload} run={trial} tokens={tokens} cached_prompt_tokens={cached} "
                f"prefill_s={timing['prefill_s']:.4f} rounds={rounds} "
                f"tokens_per_round={timing['tokens_per_round']} round_ms={1000 * decode / rounds:.3f} "
                f"draft_ms_per_round={stages['draft'] / rounds:.3f} "
                f"forward_ms_per_round={stages['forward'] / rounds:.3f} "
                f"server_decode_tokens_per_second={rate:.4f} token_sha={timing['token_sha']}"
            )
        if len(output_hashes) != 1 or not fresh_rates:
            raise ValueError(f"{workload} needs a fresh prompt and stable output across trials")
        if fresh_rates:
            print(f"{workload} fresh_runs={len(fresh_rates)} median_server_decode_tps={median(fresh_rates):.4f}")
        if warm_rates:
            print(f"{workload} cached_runs={len(warm_rates)} median_server_decode_tps={median(warm_rates):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    report(parser.parse_args().receipts)
