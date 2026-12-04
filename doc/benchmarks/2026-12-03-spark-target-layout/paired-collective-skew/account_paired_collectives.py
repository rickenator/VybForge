"""Compare corresponding NCCL kernel durations in two warmed Nsight traces."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from pathlib import Path
import sqlite3
import sys


def read_collectives(path: Path) -> list[tuple[str, int, str, int]]:
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as conn:
        kernels = conn.execute("""
            SELECT start, end, value FROM CUPTI_ACTIVITY_KIND_KERNEL K
            JOIN StringIds S ON S.id=K.shortName ORDER BY start, end
        """).fetchall()
    draft = next(start for start, _, name in kernels if name == "glm_dflash_embed_block")
    target = next(start for start, _, name in kernels if name == "glm_embed_rows" and start > draft)
    verdict = next(end for start, end, name in kernels if name == "glm_mtp_accept_greedy" and start > target)
    target_kernels = [(start, end, name) for start, end, name in kernels if target <= start < verdict]
    computes = sorted((end, name) for _, end, name in target_kernels if not name.lower().startswith("nccl"))
    compute_ends = [end for end, _ in computes]
    pairs = []
    previous_collective_end = target
    for start, end, name in target_kernels:
        if not name.lower().startswith("nccl"):
            continue
        prev_index = bisect_right(compute_ends, start) - 1
        prev = computes[prev_index][1] if prev_index >= 0 else ""
        pairs.append((name, end - start, prev, start - previous_collective_end))
        previous_collective_end = end
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_left", type=Path)
    parser.add_argument("trace_right", type=Path)
    args = parser.parse_args()
    left = read_collectives(args.trace_left)
    right = read_collectives(args.trace_right)
    if not left or [entry[0] for entry in left] != [entry[0] for entry in right]:
        parser.error("the target traces have different NCCL kernel sequences")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow((
        "sequence", "kernel", "left_us", "right_us", "left_minus_right_us",
        "left_gap_us", "right_gap_us",
        "last_completed_left_compute", "last_completed_right_compute",
    ))
    by_producer = Counter()
    shared = 0
    asymmetry = [0, 0]
    earlier_entrance = 0
    earlier_entrance_excess = 0
    for index, (left_record, right_record) in enumerate(zip(left, right), 1):
        name, left_ns, left_previous, left_gap = left_record
        _, right_ns, right_previous, right_gap = right_record
        delta = left_ns - right_ns
        writer.writerow((index, name, left_ns / 1000, right_ns / 1000, delta / 1000,
                         left_gap / 1000, right_gap / 1000, left_previous, right_previous))
        shared += min(left_ns, right_ns)
        asymmetry[0] += max(delta, 0)
        asymmetry[1] += max(-delta, 0)
        if delta != 0:
            previous = left_previous if delta > 0 else right_previous
            by_producer[previous] += abs(delta)
        if delta * (left_gap - right_gap) < 0:
            earlier_entrance += 1
            earlier_entrance_excess += abs(delta)
    print(f"Paired calls {len(left)}. Sum of shorter durations {shared / 1e6:.3f} ms. "
          f"Excess duration {asymmetry[0] / 1e6:.3f} ms on Lefty and {asymmetry[1] / 1e6:.3f} ms on Righty.",
          file=sys.stderr)
    print(f"Shorter local gap on the rank with the longer collective in {earlier_entrance} calls, "
          f"covering {earlier_entrance_excess / 1e6:.3f} ms of excess duration.", file=sys.stderr)
    for producer, duration in by_producer.most_common(6):
        print(f"{duration / 1e6:.3f} ms excess after {producer}", file=sys.stderr)


if __name__ == "__main__":
    main()
