#!/usr/bin/env python3
"""Compare live draft logit gaps with the target's verified prefix lengths."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import math
import re


CALL = re.compile(r"GLM_DEVICE_CALL started_ms=\d+ prompt_tokens=(\d+)")
MARGIN = re.compile(
    r"GLM_DEVICE_DFLASH_MARGINS round=(\d+) wanted=(\d+) accepted=(\d+) "
    r"first=(\S+) second=(\S+) third=(\S+)"
)


def read_requests(path: Path) -> dict[int, list[list[tuple[int, float]]]]:
    requests = defaultdict(list)
    context = None
    rows = []
    with path.open() as lines:
        for line in lines:
            if match := CALL.fullmatch(line.rstrip()):
                if context is not None:
                    raise ValueError("new call before the previous request completed")
                context = int(match[1])
                rows = []
            elif match := MARGIN.fullmatch(line.rstrip()):
                if context is None or int(match[1]) != len(rows) + 1:
                    raise ValueError("missing or out-of-order margin observation")
                wanted = int(match[2])
                accepted = int(match[3])
                gaps = tuple(float(match[i]) for i in range(4, 7))
                if not 0 <= accepted <= wanted <= 3 or not all(math.isfinite(x) and x >= 0 for x in gaps):
                    raise ValueError("invalid draft margin or acceptance")
                rows.append((accepted, min(gaps[:2]), wanted))
            elif line.startswith("GLM_DEVICE_SERVER_DONE rank=0 "):
                if context is None or not rows or "emitted=160" not in line:
                    raise ValueError("missing margin observations for a complete 160-token request")
                requests[context].append([(accepted, score) for accepted, score, wanted in rows if wanted >= 2])
                context = None
    if context is not None or not requests:
        raise ValueError("input lacks completed requests")
    return requests


def summarize(context: int, runs: list[list[tuple[int, float]]]) -> None:
    reference, *repeats = runs
    if any(run != reference for run in repeats):
        raise ValueError(f"repeated confidence observations differ at context {context}")
    useful = [score for accepted, score in reference if accepted >= 2]
    short = [score for accepted, score in reference if accepted < 2]
    if not useful or not short:
        raise ValueError(f"context {context} lacks one of the acceptance outcomes")
    auc = sum((1 if yes > no else 0.5 if yes == no else 0) for yes in useful for no in short)
    auc /= len(useful) * len(short)
    print(f"context={context} repeats={len(runs)} observations={len(reference)} "
          f"more_than_two_emitted={len(useful)} auc={auc:.4f} "
          f"useful_median_gap={median(useful):.4f} short_median_gap={median(short):.4f}")
    for threshold in (0.5, 1.0, 1.5, 2.0):
        saves = sum(score < threshold for score in short)
        losses = sum(score < threshold for score in useful)
        print(f"  gap_below={threshold:.1f} could_narrow={saves} useful_wide_missed={losses}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank0_log", type=Path)
    args = parser.parse_args()
    for context, runs in sorted(read_requests(args.rank0_log).items()):
        summarize(context, runs)


if __name__ == "__main__":
    main()
