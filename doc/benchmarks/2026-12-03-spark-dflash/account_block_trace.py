"""Report warmed native draft, target and cache intervals from Nsight SQLite."""
import argparse
from collections import Counter
from pathlib import Path
import sqlite3


def active_time(intervals: list[tuple[int, int]]) -> int:
    """Count overlapping GPU work once across all streams."""
    covered = 0
    cursor = 0
    for start, end in sorted(intervals):
        covered += max(0, end - max(cursor, start))
        cursor = max(cursor, end)
    return covered


def report(path: Path, all_operations: bool, target_only: bool, collectives: bool) -> None:
    with sqlite3.connect(path) as conn:
        kernels = conn.execute("""
            SELECT start, end, value FROM CUPTI_ACTIVITY_KIND_KERNEL K
            JOIN StringIds S ON S.id=K.shortName ORDER BY start
        """).fetchall()
        transfers = []
        tables = {name for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )}
        for table, label in (
            ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUDA copy"),
            ("CUPTI_ACTIVITY_KIND_MEMSET", "CUDA memset"),
        ):
            if table in tables:
                transfers.extend((start, end, label) for start, end in
                                 conn.execute(f"SELECT start, end FROM {table}"))
    if target_only:
        target = next(start for start, _, name in kernels if name == "glm_embed_rows")
        verdict = next(end for start, end, name in kernels
                       if name == "glm_head_pick_rank_pair" and start > target)
        phases = [("target and verifier", target, verdict)]
    else:
        draft = next(start for start, _, name in kernels if name == "glm_dflash_embed_block")
        target = next(start for start, _, name in kernels if name == "glm_embed_rows" and start > draft)
        verdict = next(end for start, end, name in kernels if name == "glm_mtp_accept_greedy" and start > target)
        done = max(end for start, end, _ in kernels if start >= verdict)
        phases = [("draft", draft, target), ("target and verifier", target, verdict), ("context commit", verdict, done)]
    print(path.name)
    for phase, begin, end in phases:
        print(f"{phase}: {(end - begin) / 1e6:.3f} ms elapsed")
        totals = Counter()
        nccl = []
        other = []
        for start, stop, name in kernels + transfers:
            first, last = max(begin, start), min(end, stop)
            if first < last:
                totals[name] += last - first
                intervals = nccl if name.lower().startswith("nccl") else other
                intervals.append((first, last))
        active = active_time(nccl + other)
        overlap = sum(totals.values()) - active
        print(f"  {active / 1e6:.3f} ms covered by GPU work, including {overlap / 1e6:.3f} ms of overlapping operations")
        print(f"  {(end - begin - active) / 1e6:.3f} ms outside recorded GPU work")
        if collectives:
            nccl_active = active_time(nccl)
            nccl_overlap = nccl_active + active_time(other) - active
            print(f"  {(nccl_active - nccl_overlap) / 1e6:.3f} ms NCCL only, "
                  f"{nccl_overlap / 1e6:.3f} ms NCCL overlapped by another GPU operation")
        for name, elapsed in totals.most_common(None if all_operations else 6):
            print(f"  {name} {elapsed / 1e6:.3f} ms summed GPU operations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="report every operation")
    parser.add_argument("--target-only", action="store_true", help="trace a native lookup window")
    parser.add_argument("--collectives", action="store_true", help="show NCCL time with and without overlap")
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    for trace in args.traces:
        report(trace, args.all, args.target_only, args.collectives)


if __name__ == "__main__":
    main()
