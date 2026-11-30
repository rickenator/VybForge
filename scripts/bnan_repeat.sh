#!/usr/bin/env bash
# bnan_repeat.sh -- repeat a P6_MOE_BATCH=1 pair run until the NaN probes fire, then stop and say where.
#
# WHY: the batched-MoE NaN is INTERMITTENT (doc/RT-NAN-FINDING.md): brt6/7/8 logged MOEB_ACCNAN while
# brt45 has a byte-identical TP_RANK_ENV line and is clean, and so were brt9, moebnan1 and bnan_a. A
# single clean run disproves nothing, so the reproducer has to be repeated, and the probes are
# one-shot-capped -- a clean run leaves no trace of how far it got. This stops at the first run whose
# logs carry MOEB_ACCNAN or MOEB_PROBE1 and prints the probe lines, so the run that would otherwise be
# the last of a blind batch becomes the one you read.
#
# The probe that matters is MOEB_PROBE1: `act` clean with `accr` NaN puts the fault inside the down
# fused_proj_all (stage 3 decode / stage 4 reduce / stage 5 yhat or its sv table); `act` already NaN
# puts it in the gate/up calls or the swiglu.
#
# Usage: scripts/bnan_repeat.sh [REPEATS] [NLAY] [NSTEPS]
#   env passes through to tp_pair.sh (P6_BFCACHE_GB=16 is the fidelity-safe budget, DIGEST=0 keeps the
#   repeats cheap -- this is a fault hunt, not a gate; gate separately with DIGEST=1).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPEATS="${1:-3}"
NLAY="${2:-45}"
NSTEPS="${3:-2}"
TS_L=lefty.tail62b3b3.ts.net
TS_R=righty.tail62b3b3.ts.net

hit() {  # $1 = run tag
  local t=$1 h out
  for h in "$TS_L" "$TS_R"; do
    out=$(ssh -o ConnectTimeout=8 -o IdentitiesOnly=yes "$h" \
      "grep -hE 'MOEB_ACCNAN|MOEB_PROBE1' /tmp/tp2_${t}_rank*.log 2>/dev/null" || true)
    if [ -n "$out" ]; then printf 'BNAN_HIT %s %s\n%s\n' "$t" "$h" "$out"; return 0; fi
  done
  return 1
}

echo "bnan_repeat: $REPEATS runs of NLAY=$NLAY NSTEPS=$NSTEPS moebatch=1 (stop at first probe hit)"
i=1
while [ "$i" -le "$REPEATS" ]; do
  tag="bnan_r${i}_$(date +%H%M%S)"
  echo "== run $i/$REPEATS tag=$tag"
  if ! bash "$ROOT/scripts/hx_run.sh" pair "$NLAY" "$NSTEPS" "$tag"; then
    echo "   run $tag FAILED at the launcher (not a probe hit) -- continuing"
  fi
  if hit "$tag"; then
    echo "BNAN_REPEAT: fault captured in run $i (artifacts/tp2/$tag)"
    exit 0
  fi
  # An empty group is normal (rank owns only even ids under stp=2), so MOEB_E0 alone is not a hit --
  # report it as a gauge, not a failure.
  for h in "$TS_L" "$TS_R"; do
    ssh -o ConnectTimeout=8 -o IdentitiesOnly=yes "$h" \
      "grep -h 'MOEB_E0' /tmp/tp2_${tag}_rank*.log 2>/dev/null | sed 's/^/   gauge /'" || true
  done
  i=$((i + 1))
done
echo "BNAN_REPEAT: no probe hit in $REPEATS runs -- the fault is rarer than that; raise REPEATS"
exit 1
