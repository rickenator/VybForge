#!/bin/bash
# Interleaved A/B for the packed-weight residency port (deq_cached / P6_DEQ_RES):
#   arm on  = VYBFORGE_DEQ_RES=1  (default: packed bytes stay resident, deq runs on the device copy)
#   arm off = VYBFORGE_DEQ_RES=0  (every deq_cached site back to read+upload from disk)
# Same binary, alternating arms, repeated. Rule: never claim speed from one run -- report the spread.
# Gates per leg: CHAIN_OK, 232/232 digests identical to /tmp/baseline_pre_pblock.txt, rc=700 = 0,
# and dqres= must appear in TP_RANK_ENV (the node's tp_rank.sh is the one that runs).
set -u
cd /home/rick/Projects/VybForge
H=righty.tail62b3b3.ts.net
for i in 1 2; do
  for arm in on off; do
    if [ "$arm" = "on" ]; then v=1; else v=0; fi
    STAMP=ab_r${v}_${i} VYBFORGE_DEQ_RES=$v bash scripts/measure_reads.sh 45 2 0 > /tmp/ab_res_${arm}_$i.txt 2>&1
    echo "== ARM=$arm (VYBFORGE_DEQ_RES=$v) rep=$i"
    grep -E "SEC STEP|CHAIN_OK|CHAIN_FAIL" /tmp/ab_res_${arm}_$i.txt | head -3
    LOG=$(grep -oE "log=[^ ]*" /tmp/ab_res_${arm}_$i.txt | head -1 | cut -d= -f2)
    CH=${LOG%.log}_chain.txt
    timeout 60 ssh -o ConnectTimeout=10 $H "
      echo -n '  dqres='; grep -oE 'dqres=[01]' $LOG | head -1 | cut -d= -f2
      grep -E 'SEC KSTAT' $LOG | tail -1 | sed 's/^/  /'
      awk '/SEC stageS/{s+=\$3} END{printf \"  stageS_sum=%d\n\", s}' $LOG
      echo -n '  gxread_step_bytes='; awk '/SEC GXREAD /{split(\$3,a,\"=\"); if(p!=\"\"){printf \"%d \", a[2]-p}; p=a[2]}' $LOG; echo
      echo -n '  rc700='; grep -c 'rc=700' $LOG
      diff -q /tmp/baseline_pre_pblock.txt $CH >/dev/null 2>&1 && echo '  digests=IDENTICAL' || echo '  digests=DIFFER'
      grep -E 'BF16_USED' $LOG | tail -1 | sed 's/^/  /'"
  done
done
echo AB_DONE
