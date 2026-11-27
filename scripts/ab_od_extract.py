#!/usr/bin/env python3
"""Extract the STEP-87 A/B numbers from one engine log, sliced into decode steps.

Slicing note: the engine prints a layer's SEC_MOE2/moekern/vramfill lines BEFORE the line
`step<K> layer <N> done`, and the `SEC STEP t=<K>` summary line comes after its own layers but the NEXT
step's layer lines follow it. So per-layer lines are attributed to the step of the marker that follows
them, not to "the last SEC STEP seen" (that misattributes a whole step -- it did, first version).

Reports per step: ms, rshit/rsmiss, vffill/vfrefuse/vffull/vfms, mean experts ms/layer, mean router/shared,
summed moekern res/read ms. `experts` is wall clock, so it is always quoted with rshit and readMs.
"""
import re
import sys


def parse(path):
    sections = {}
    pending = []
    step_re = re.compile(r"SEC STEP t=(\d+) (.*)$")
    marker_re = re.compile(r"^step(\d+) layer (\d+) done")
    moe2_re = re.compile(r"SEC_MOE2 .*router=(\d+) experts=(\d+) shared=(\d+)")
    mk_re = re.compile(r"SEC moekern experts=(\d+) res=(\d+) read=(\d+) sub=(\d+) proj=(\d+)")
    vf_re = re.compile(r"SEC vramfill l=(\d+) ms=(\d+) n=(\d+) used_gb=(\d+)")
    with open(path, errors="replace") as fh:
        for ln in fh:
            m = marker_re.search(ln)
            if m:
                k = int(m.group(1))
                d = sections.setdefault(k, {"moe2": [], "mk": [], "vf": [], "rest": ""})
                for kind, val in pending:
                    d[kind].append(val)
                pending = []
                continue
            m = step_re.search(ln)
            if m:
                k = int(m.group(1))
                sections.setdefault(k, {"moe2": [], "mk": [], "vf": [], "rest": ""})["rest"] = m.group(2)
                continue
            m = moe2_re.search(ln)
            if m:
                pending.append(("moe2", tuple(int(x) for x in m.groups())))
                continue
            m = mk_re.search(ln)
            if m:
                pending.append(("mk", tuple(int(x) for x in m.groups())))
                continue
            m = vf_re.search(ln)
            if m:
                pending.append(("vf", tuple(int(x) for x in m.groups())))
    return sections


def field(rest, key):
    m = re.search(r"\b" + key + r"=([-\d.]+)", rest or "")
    return int(m.group(1)) if m else -1


def main():
    name, vgb, od, dig, path = sys.argv[1:6]
    sec = parse(path)
    print("  LEG %s vram_gb=%s od=%s digest=%s" % (name, vgb, od, dig))
    for t in sorted(sec):
        d = sec[t]
        r = d["rest"]
        moe2, mk, vf = d["moe2"], d["mk"], d["vf"]
        n = max(len(moe2), 1)
        me = sum(x[1] for x in moe2) / n if moe2 else -1.0
        mr = sum(x[0] for x in moe2) / n if moe2 else -1.0
        ms = sum(x[2] for x in moe2) / n if moe2 else -1.0
        res = sum(x[1] for x in mk)
        rd = sum(x[2] for x in mk)
        print(
            "    step%d ms=%d rshit=%d rsmiss=%d vffill=%d vfrefuse=%d vffull=%d vfms=%d | "
            "experts=%.1f ms/layer (n=%d) router=%.1f shared=%.1f | moekern res=%d read=%d"
            % (t, field(r, "ms"), field(r, "rshit"), field(r, "rsmiss"), field(r, "vffill"),
               field(r, "vfrefuse"), field(r, "vffull"), field(r, "vfms"), me, len(moe2), mr, ms, res, rd)
        )
        if vf:
            print("      fill: lines=%d n=%d ms=%d used_gb_max=%d"
                  % (len(vf), sum(x[2] for x in vf), sum(x[1] for x in vf), max(x[3] for x in vf)))


if __name__ == "__main__":
    main()
