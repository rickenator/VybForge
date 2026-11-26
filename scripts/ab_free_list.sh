#!/bin/bash
# Interleaved A/B for the free list: same node, same binary SOURCE, alternating arms, repeated.
# Arm "on"  = HEAD engine (free list, 64 MB threshold)
# Arm "off" = 502ddde engine (no free list at all)
# Per the session rule: never claim speed from one run -- alternate, repeat, report the spread.
set -u
cd /home/rick/Projects/VybForge
cp native/glm53/glm_engine.vyb /tmp/eng_FL_on.vyb
git show 502ddde:native/glm53/glm_engine.vyb > /tmp/eng_FL_off.vyb

for i in 1 2; do
  for arm in on off; do
    if [ "$arm" = "on" ]; then cp /tmp/eng_FL_on.vyb native/glm53/glm_engine.vyb
    else cp /tmp/eng_FL_off.vyb native/glm53/glm_engine.vyb; fi
    bash scripts/measure_reads.sh 45 2 0 > /tmp/ab_fl_${arm}_$i.txt 2>&1
    rc=$?
    echo "== ARM=$arm rep=$i rc=$rc"
    grep -E "SEC STEP|CHAIN_OK|CHAIN_FAIL" /tmp/ab_fl_${arm}_$i.txt | head -3
    LOG=$(grep -oE "log=[^ ]*" /tmp/ab_fl_${arm}_$i.txt | cut -d= -f2)
    CH=${LOG%.log}_chain.txt
    timeout 40 ssh -o ConnectTimeout=10 righty.tail62b3b3.ts.net \
      "awk '/SEC stageS/{s+=\$3} END{print \"  stageS=\" s}' $LOG 2>/dev/null; \
       echo -n '  rc700='; grep -c 'rc=700' $LOG 2>/dev/null; \
       diff -q /tmp/baseline_pre_pblock.txt $CH >/dev/null 2>&1 && echo '  digests=IDENTICAL' || echo '  digests=DIFFER'"
  done
done
cp /tmp/eng_FL_on.vyb native/glm53/glm_engine.vyb
echo AB_DONE
