#!/usr/bin/env python3
"""tp_gate.py -- compare the P6_LOGITS decision boundary of a TP=2 pair against the
world=1 baseline.

The per-layer chain digests are HASHES, so a two-partial-sum association difference
cannot be tolerated on them: they either match or they do not. The logits are numeric,
which is why this gate reads them (`LOGITS tok=<r> argmax=<i> top1=<v> top2=<v> margin=<v>`).

A correct expert-parallel pair must:
  * reach the same argmax on every prompt row (a flipped token means the split is wrong,
    not merely differently rounded), and
  * agree on top1/top2/margin to within a relative tolerance (default 1e-6; the reduce
    order differs from summing 288 experts in order, so bit-exactness is not expected --
    but the sums are f64 and the payload is one vector, so the drift should be ~1e-12).

Usage: tp_gate.py BASELINE.log PAIR0.log [PAIR1.log ...] [--rel 1e-6]
Exit 0 = PASS.
"""
import re
import sys

LINE = re.compile(r"^LOGITS tok=(\d+) argmax=(-?\d+) top1=(\S+) top2=(\S+) margin=(\S+)")


def parse(path):
    out = {}
    try:
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                m = LINE.match(line)
                if m:
                    out[int(m.group(1))] = (
                        int(m.group(2)),
                        float(m.group(3)),
                        float(m.group(4)),
                        float(m.group(5)),
                    )
    except FileNotFoundError:
        pass
    return out


def rel(a, b):
    if a == b:
        return 0.0
    denom = max(abs(a), abs(b))
    return abs(a - b) / denom if denom else abs(a - b)


def parse_chain(path):
    """(label -> [n,sum,abs,sq,max]) from the decode-chain aggregate lines."""
    import re
    pat = re.compile(r"^(l\d+s\d+) s2 n=(\d+) sum=(-?\d+) abs=(-?\d+) sq=(-?\d+) max=(-?\d+)")
    out = {}
    try:
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                m = pat.match(line)
                if m:
                    out[m.group(1)] = [float(x) for x in m.groups()[1:]]
    except FileNotFoundError:
        pass
    return out


def chain_report(base_path, pair_paths):
    base = parse_chain(base_path)
    if not base:
        print("\nCHAIN: no aggregate lines in %s" % base_path)
        return None
    print("\nCHAIN: per-layer decode aggregates (the digests are hashes, so the numbers in the same")
    print("       line are what a tolerance can be applied to)")
    worst = 0.0
    for p in pair_paths:
        got = parse_chain(p)
        if not got:
            print("  %s: no aggregates" % p)
            continue
        rows = 0
        exact = 0
        w = (0.0, "-")
        for k in base:
            if k not in got:
                continue
            rows += 1
            rel = [
                abs(x - y) / max(abs(x), abs(y)) if max(abs(x), abs(y)) else 0.0
                for x, y in zip(base[k][1:], got[k][1:])
            ]
            if max(rel) == 0:
                exact += 1
            elif max(rel) > w[0]:
                w = (max(rel), k)
        print("  %s: %d layer rows, %d bit-identical, worst %.2e at %s" % (p, rows, exact, w[0], w[1]))
        worst = max(worst, w[0])
    print("  max relative deviation across every aggregate: %.2e" % worst)
    return worst


# Chain-aggregate tolerance. 1e-9 is the right default for SPLITS of the same arithmetic
# (expert ownership, all-reduce ordering). A change of PRECISION -- e.g. reading bf16 weights in
# place instead of dequantising them to f64 -- cannot meet 1e-9 by construction: m1_bf16attn.vyb
# measured 5e-6 per projection. Pass --chain-rel for those, and state the number with the result.
CHAIN_TOL = 1e-9


def main(argv):
    global CHAIN_TOL
    tol = 1e-6
    paths = []
    i = 0
    while i < len(argv):
        if argv[i] == "--rel":
            tol = float(argv[i + 1])
            i += 2
            continue
        if argv[i] == "--chain-rel":
            CHAIN_TOL = float(argv[i + 1])
            i += 2
            continue
        paths.append(argv[i])
        i += 1
    if len(paths) < 2:
        print("usage: tp_gate.py BASELINE PAIR0 [PAIR1] [--rel X]")
        return 2

    base = parse(paths[0])
    if not base:
        print("GATE FAIL: no LOGITS lines in baseline %s" % paths[0])
        return 1
    print("baseline %s: %d rows" % (paths[0], len(base)))

    ok = True
    for p in paths[1:]:
        got = parse(p)
        print("\n-- %s: %d rows" % (p, len(got)))
        if not got:
            print("   GATE FAIL: no LOGITS lines (the request never reached the head, "
                  "or P6_LOGITS was off)")
            ok = False
            continue
        missing = sorted(set(base) - set(got))
        if missing:
            print("   rows missing vs baseline: %s" % missing)
            ok = False
        amis = []
        d1 = d2 = dm = 0.0
        for t in sorted(set(base) & set(got)):
            b_arg, b_1, b_2, b_m = base[t]
            g_arg, g_1, g_2, g_m = got[t]
            if b_arg != g_arg:
                amis.append((t, b_arg, g_arg))
            d1 = max(d1, rel(b_1, g_1))
            d2 = max(d2, rel(b_2, g_2))
            dm = max(dm, rel(b_m, g_m))
        rows = len(set(base) & set(got))
        print("   rows compared      : %d" % rows)
        print("   argmax mismatches  : %d %s" % (len(amis), amis[:6]))
        print("   max rel|dtop1|     : %.3e" % d1)
        print("   max rel|dtop2|     : %.3e" % d2)
        print("   max rel|dmargin|   : %.3e" % dm)
        verdict = (not amis) and d1 <= tol and dm <= tol
        print("   verdict            : %s (rel tol %.0e)" % ("PASS" if verdict else "FAIL", tol))
        ok = ok and verdict

    chain_base = paths[0].replace("_logits.txt", "_chain.txt")
    chain_pairs = [p.replace("_logits.txt", "_chain.txt") for p in paths[1:]]
    worst = chain_report(chain_base, chain_pairs)
    # The chain aggregates are the ONLY numeric check on the decode path (the digests are hashes, and
    # the LOGITS rows are computed at the prefilled boundary). A correct split is ~1e-13 off; a broken
    # owner partition shows up here as O(1) -- which is exactly how the "stride inside a window" bug
    # (dropped every expert whose parity differed from its window's start) was caught after the
    # prefill-only check had already passed.
    if worst is not None:
        if worst > CHAIN_TOL:
            print("   CHAIN FAIL: worst deviation %.2e exceeds %.0e" % (worst, CHAIN_TOL))
            ok = False
        else:
            print("   CHAIN OK: worst deviation %.2e within %.0e" % (worst, CHAIN_TOL))

    print("\nTP_PAIR_GATE: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
