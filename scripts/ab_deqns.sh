#!/bin/bash
# Interleaved A/B for the deq-sync removal: same node, alternating arms, repeated.
#   arm on  = VYBFORGE_DEQ_NOSYNC=1   (no cuCtxSynchronize per dequantise)
#   arm off = VYBFORGE_DEQ_NOSYNC=0   (historical: 276 full device syncs per token)
# Rule: never claim speed from one run -- alternate, repeat, report the spread.
set -u
cd /home/rick/Projects/VybForge

for i in 1 2; do
  for arm in on off; do
    if [ "$arm" = "on" ]; then v=1; else v=0; fi
    VYBFORGE_DEQ_NOSYNC=$v bash scripts/measure_reads.sh 45 2 0 > /tmp/ab_ns_${arm}_$i.txt 2>&1
    rc=$?
    echo "== ARM=$arm rep=$i rc=$rc"
    grep -E "SEC STEP|CHAIN_OK|CHAIN_FAIL" /tmp/ab_ns_${arm}_$i.txt | head -3
    LOG=$(grep -oE "log=[^ ]*" /tmp/ab_ns_${arm}_$i.txt | cut -d= -f2)
    CH=${LOG%.log}_chain.txt
    timeout 40 ssh -o ConnectTimeout=10 righty.tail62b3b3.ts.net \
      "echo -n '  deqns='; grep -oE 'deqns=[01]' $LOG | head -1 | cut -d= -f2; \
       awk '/SEC stageS/{s+=\$3} END{print \"  stageS=\" s}' $LOG 2>/dev/null; \
       echo -n '  rc700='; grep -c 'rc=700' $LOG 2>/dev/null; \
       diff -q /tmp/baseline_pre_pblock.txt $CH >/dev/null 2>&1 && echo '  digests=IDENTICAL' || echo '  digests=DIFFER'"
  done
done
echo AB_DONE
