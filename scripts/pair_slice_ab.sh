#!/usr/bin/env bash
# pair_slice_ab.sh -- interleaved A/B of the bulk-copy arm (VYBFORGE_SLICE) on the pair.
#
# Arms: C S S C, so the box's drift (measured up to 1.9x between runs) is bracketed by the control legs rather
# than absorbed into a single comparison. Both arms run the SAME compiled engine: the knob is a runtime env var.
#
# Report the LAST step of each leg (step 0 is the fill) plus the per-layer stageS windows, and the chain md5 of
# every leg (the two arms must agree -- a copy cannot change the answer).
set -u
NL="${1:-45}"
NS="${2:-4}"
TAGBASE="${3:-sab}"
cd "$(dirname "$0")/.." || exit 1
export P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=1 SERVE_DUMP=0 GX_DIR=/srv/models/glm53-checkpoint
export VRAM_GB="${VRAM_GB:-40}"

run_leg() { # $1 = tag, $2 = SLICE
    echo "=== leg $1 SLICE=$2"
    SLICE="$2" bash scripts/tp_pair.sh pair "$NL" "$NS" "$1" 2>&1 | tail -3
    md5sum "artifacts/tp2/$1/rank0_chain.txt" 2>/dev/null | cut -c1-14
}

run_leg "${TAGBASE}C1" 0
run_leg "${TAGBASE}S1" 1
run_leg "${TAGBASE}S2" 1
run_leg "${TAGBASE}C2" 0

echo "=== summary (last step ms, rank0/rank1)"
python3 - "$TAGBASE" <<'PY'
import re, sys, os
base = sys.argv[1]
for leg in ("C1","S1","S2","C2"):
    tag = base + leg
    row = []
    for r in ("rank0","rank1"):
        p = f"artifacts/tp2/{tag}/{r}.log"
        if not os.path.exists(p):
            row.append("missing"); continue
        L = open(p, errors="replace").read()
        steps = re.findall(r"SEC STEP t=(\d+) ms=(\d+)", L)
        if not steps:
            row.append("nosteps"); continue
        last = [s for s in steps if s[0] == steps[-1][0]][-1]
        row.append(last[1])
    print(f"  {tag:12s} {row[0]:>8s} / {row[1]:>8s}")
PY
