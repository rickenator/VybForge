#!/usr/bin/env bash
# ab_vram_od.sh -- STEP 87: interleaved A/B for ON-DEMAND device residency of routed experts.
#
# usage: bash scripts/ab_vram_od.sh  name:vram_gb:od:digest [name:vram_gb:od:digest ...]
# usage: name:vram_gb:od:digest[:nsteps[:copy]]
#   e.g. bash scripts/ab_vram_od.sh A1:0:0:0 B1:12:1:0 A2:0:0:0 B2:12:1:0 Ga:0:0:1 Gb:12:1:1
#        bash scripts/ab_vram_od.sh Xa:0:0:0:6 Xb:16:1:0:6:1 Xc:16:1:0:6:0   (6 steps; :1 = DtoD copy arm, :0 = pointer)
#
# Arms are interleaved on purpose: the slab competes with the page cache on this unified-memory box, so a
# sequential A,B compares two cache states (STEP 86: t1 moved 16.9 -> 43.1 s from eviction alone).
# Every leg writes its own node log and chain; the summary file collects rshit/experts/readMs/t1 so the
# four numbers are always read together.
#
# ONE JOB PER NODE. measure_reads.sh kills every glm_serve at the start of every leg, so a second runner
# started while a first is mid-leg destroys that leg: measured 2026-11-27, an overlapping job's legs ended
# rc=7 "process exited before the after-snapshot" (one died at step 4 of 6, the other before its first step)
# and both jobs' cache state was garbage. The lock below makes that impossible instead of something to remember.
set -u
LOCK=/tmp/vybforge_ab_node.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "ABORT: another ab_vram_od.sh job holds $LOCK (one job per node -- legs kill each other's engines)"
  exit 3
fi
OUT="${OUT:-/tmp/ab_od_summary.txt}"
H=righty.tail62b3b3.ts.net
SUM_PY=scripts/ab_od_extract.py

for spec in "$@"; do
  IFS=: read -r NAME VGB OD DIG NS CP RF UK HC IX <<< "$spec"
  NS="${NS:-2}"
  CP="${CP:-0}"
  RF="${RF:-1}"
  UK="${UK:-1}"
  HC="${HC:-1}"
  IX="${IX:-1}"
  LEGLOG=/tmp/leg_${NAME}.txt
  echo "=== LEG $NAME vram_gb=$VGB od=$OD digest=$DIG nsteps=$NS copy=$CP rfskip=$RF ukmcache=$UK hcache_gb=$HC idx=$IX start=$(date +%H:%M:%S)" | tee -a "$OUT"
  VYBFORGE_IDX_REFRESH="$IX" P6_HCACHE_GB="$HC" VYBFORGE_VRAM_OD="$OD" VYBFORGE_VRAM_COPY="$CP" VYBFORGE_RFSKIP="$RF" VYBFORGE_UKMCACHE="$UK" VYBFORGE_DIGEST="$DIG" bash scripts/measure_reads.sh 45 "$NS" "$VGB" > "$LEGLOG" 2>&1
  RC=$?
  echo "    rc=$RC  end=$(date +%H:%M:%S)" | tee -a "$OUT"
  LOGF=$(grep -o 'log=[^ ]*' "$LEGLOG" | head -1 | cut -d= -f2 | tr -d ')')
  CH=$(grep -o 'chain=[^ ]*' "$LEGLOG" | head -1 | cut -d= -f2 | tr -d ')')
  echo "    node_log=$LOGF chain=$CH" | tee -a "$OUT"
  grep -E 'rchar|read_bytes|syscr|engine vram' "$LEGLOG" | sed 's/^/    /' | tee -a "$OUT"
  LOC=/home/rick/.hermes/cache/scratch/leg_${NAME}.log
  if [ -n "${LOGF:-}" ] && ssh -o ConnectTimeout=8 "$H" "cp $LOGF /tmp/pull_${NAME}.log" && \
     scp -q "$H:/tmp/pull_${NAME}.log" "$LOC"; then
    python3 "$SUM_PY" "$NAME" "$VGB" "$OD" "$DIG" "$LOC" | tee -a "$OUT"
    if [ "$DIG" = "1" ]; then
      scp -q "$H:$CH" "/home/rick/.hermes/cache/scratch/chain_${NAME}.txt" && \
        echo "    chain_lines=$(wc -l < /home/rick/.hermes/cache/scratch/chain_${NAME}.txt) chain_md5=$(md5sum < /home/rick/.hermes/cache/scratch/chain_${NAME}.txt | cut -c1-8)" | tee -a "$OUT"
    fi
  else
    echo "    PULL FAILED (log not fetched)" | tee -a "$OUT"
  fi
  echo "" | tee -a "$OUT"
done
echo "ALL LEGS DONE $(date +%H:%M:%S) -> $OUT" | tee -a "$OUT"
