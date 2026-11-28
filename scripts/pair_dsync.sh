#!/usr/bin/env bash
# pair_dsync.sh -- where does the lag accrue? Runs the pair with VYBFORGE_DSYNC=1 (a per-layer arrival stamp on
# BOTH ranks, ms since the step started) and prints the rank gap per layer, plus the layers where it opens.
#
# The desync has only ever been inferred from block windows (attention 2,037 vs 4,322 ms on identical work). This
# measures it directly: for each step and layer, gap(t,n) = rank1_ms - rank0_ms, and the DIFFERENCE of gaps between
# consecutive layers is where one rank spends more than the other.
#
# USAGE: bash scripts/pair_dsync.sh [nsteps]
set -u
cd "$(dirname "$0")/.." || exit 1
N="${1:-6}"
OUT=/tmp/pair_dsync.txt
: > "$OUT"
say() { echo "$@" | tee -a "$OUT"; }
say "=== dsync: VYBFORGE_DSYNC=1, $N steps, full coverage, digests off"
VRAM_GB=78 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=0 SERVE_DUMP=0 DSYNC=1 \
  GX_DIR=/srv/models/glm53-checkpoint bash scripts/tp_pair.sh pair 45 "$N" dsync >>"$OUT" 2>&1
python3 - "$OUT" <<'PY'
import re,sys
out=sys.argv[1]
def series(p):
    d={}
    for l in open(p,errors="replace"):
        m=re.search(r"DSY t=(\d+) n=(\d+) ms=(\d+)",l)
        if m: d[(int(m.group(1)),int(m.group(2)))]=int(m.group(3))
    return d
a=series("artifacts/tp2/dsync/rank0.log"); b=series("artifacts/tp2/dsync/rank1.log")
keys=sorted(set(a)&set(b))
lines=[]
if not keys:
    lines.append("  no DSY lines (knob did not reach the engine?)")
else:
    lines.append(f"  {len(keys)} (step,layer) pairs on both ranks")
    # per-step summary: final gap and the layers where the gap grew most
    for t in sorted({k[0] for k in keys}):
        ks=[k for k in keys if k[0]==t]
        if not ks: continue
        end0=a[ks[-1]]; end1=b[ks[-1]]
        gaps=[(k[1], b[k]-a[k]) for k in ks]
        d=[(gaps[i][0], gaps[i][1]-gaps[i-1][1]) for i in range(1,len(gaps))]
        worst=sorted(d,key=lambda x:-x[1])[:4]
        lines.append(f"  step {t}: end rank0={end0} rank1={end1} gap={end1-end0} ms | largest per-layer gap growth: "
                     + ", ".join(f"n{n}:{v:+d}" for n,v in worst))
    # one full series for the last step
    t=max(k[0] for k in keys)
    ks=[k for k in keys if k[0]==t]
    lines.append(f"  series (step {t}): " + " ".join(f"n{k[1]}:{b[k]-a[k]:+d}" for k in ks))
open(out,"a").write("\n".join(lines)+"\n")
print("\n".join(lines))
PY
say "DSYNC DONE -> $OUT"
