"""Report warmed native draft, target and cache intervals from Nsight SQLite."""
from collections import Counter
from pathlib import Path
import sqlite3
import sys


def report(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        kernels = conn.execute("""
            SELECT start, end, value FROM CUPTI_ACTIVITY_KIND_KERNEL K
            JOIN StringIds S ON S.id=K.shortName ORDER BY start
        """).fetchall()
    draft = next(start for start, _, name in kernels if name == "glm_dflash_embed_block")
    target = next(start for start, _, name in kernels
                  if name == "glm_embed_rows" and start > draft)
    verdict = next(end for start, end, name in kernels
                   if name == "glm_mtp_accept_greedy" and start > target)
    done = max(end for start, end, _ in kernels if start >= verdict)
    print(path.name)
    for phase, begin, end in (
        ("draft", draft, target),
        ("target and verifier", target, verdict),
        ("context commit", verdict, done),
    ):
        print(f"{phase}: {(end - begin) / 1e6:.3f} ms elapsed")
        totals = Counter()
        for start, stop, name in kernels:
            if begin <= start < end:
                totals[name] += stop - start
        for name, elapsed in totals.most_common(6):
            print(f"  {name} {elapsed / 1e6:.3f} ms summed kernels")


for argument in sys.argv[1:]:
    report(Path(argument))
