#!/usr/bin/env bash
# pair_alt.sh -- two things the per-run A/B could not do:
#
#   A) ROUTER-INPUT DIAGNOSTIC. Run the pair with ATTN_SPLIT=1 and VYBFORGE_RTDG=1, then compare the `RT_IN
#      ekey=<n> digest` lines between rank0 and rank1. Both ranks must see the same router input for a layer;
#      if they do while the chosen experts differ, the router reads something other than its argument (that is
#      the open STEP 109 question).
#
#   B) INTERLEAVED ARM TIMING. One process, `asplit=alt`: the attention split flips every decode step, so steps
#      0,2,4.. run split and 1,3,5.. run unsplit IN THE SAME WARM WINDOW. The 1.9x drift between separate runs
#      (STEP 106/108) cancels by construction. Report mean/median per arm plus the per-step series.
#
# USAGE: bash scripts/pair_alt.sh diag   |   bash scripts/pair_alt.sh ab [nsteps]
set -u
cd "$(dirname "$0")/.." || exit 1
MODE="${1:-ab}"
N="${2:-8}"
OUT="/tmp/pair_alt_$MODE.txt"
: > "$OUT"
say() { echo "$@" | tee -a "$OUT"; }

case "$MODE" in
  diag)
    say "=== diag: ATTN_SPLIT=1 + RTDG=1, 2 steps (router input on both ranks)"
    VRAM_GB=78 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=0 SERVE_DUMP=0 RTDG=1 \
      GX_DIR=/srv/models/glm53-checkpoint ATTN_SPLIT=1 \
      bash scripts/tp_pair.sh pair 45 2 altdiag >>"$OUT" 2>&1
    for R in rank0 rank1; do
      L="artifacts/tp2/altdiag/$R.log"
      say "  $R: $(grep -c 'RT_IN' "$L" 2>/dev/null) RT_IN lines, $(grep -c 'attnshare' "$L" 2>/dev/null) shares"
      grep 'RT_IN' "$L" 2>/dev/null | sed -n '1,3p' | sed 's/^/    /' >>"$OUT"
    done
    # per-eKey comparison
    python3 - "$OUT" <<'PY'
import re,sys
out=sys.argv[1]
def rd(p):
    d={}
    for l in open(p,errors="replace"):
        m=re.search(r"RT_IN ekey=(\d+) (\S+) n=(\d+) sum=(\S+) abs=(\S+) sq=(\S+) max=(\S+)",l)
        if m: d.setdefault(int(m.group(1)),[]).append(m.groups()[1:])
    return d
a=rd("artifacts/tp2/altdiag/rank0.log"); b=rd("artifacts/tp2/altdiag/rank1.log")
keys=sorted(set(a)&set(b))
same=sum(1 for k in keys if a[k]==b[k])
lines=[f"  RT_IN: {len(keys)} layers compared, identical on {same}"]
bad=[k for k in keys if a[k]!=b[k]][:3]
for k in bad:
    lines.append(f"    first divergence ekey={k}: r0={a[k][0]} r1={b[k][0]}")
open(out,"a").write("\n".join(lines)+"\n")
print("\n".join(lines))
PY
    ;;
  ab)
    say "=== ab: asplit=alt inside ONE process, $N steps (even = split, odd = control)"
    VRAM_GB=78 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=0 SERVE_DUMP=0 EXTRA_Q="asplit=alt" \
      GX_DIR=/srv/models/glm53-checkpoint bash scripts/tp_pair.sh pair 45 "$N" altab >>"$OUT" 2>&1
    python3 - "$OUT" "$N" <<'PY'
import re,sys
out,N=sys.argv[1],int(sys.argv[2])
def steps(p):
    d={}
    for l in open(p,errors="replace"):
        m=re.search(r"SEC STEP t=(\d+) ms=(\d+)",l)
        if m: d[int(m.group(1))]=int(m.group(2))
    return d
for r in ("rank0","rank1"):
    s=steps(f"artifacts/tp2/altab/{r}.log")
    if not s: print(f"  {r}: no steps"); continue
    on=[v for k,v in sorted(s.items()) if k%2==0]; off=[v for k,v in sorted(s.items()) if k%2==1]
    series=" ".join(f"t{k}={v}" for k,v in sorted(s.items()))
    m_on=sum(on)/len(on) if on else 0; m_off=sum(off)/len(off) if off else 0
    line=(f"  {r}: {series}\n"
          f"     arm ON  mean={m_on:.0f} ms (n={len(on)})   arm OFF mean={m_off:.0f} ms (n={len(off)})"
          f"   delta={(m_on-m_off)/m_off*100:+.1f}%" if m_off else f"  {r}: {series}")
    open(out,"a").write(line+"\n"); print(line)
PY
    ;;
  *) echo "usage: pair_alt.sh diag|ab [nsteps]"; exit 2 ;;
esac
