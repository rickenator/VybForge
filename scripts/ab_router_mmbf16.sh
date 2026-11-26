#!/bin/bash
# Router consumer swap (VYBFORGE_MMBF16), timing mode: digests OFF (STEP 43), 3 interleaved pairs.
#   arm on  = 1  router weights consumed as resident bf16 (mm_bf16), no f64 matrix
#   arm off = 0  f64 deq + mm_host at the router
# The router already has its own printed per-layer window (`SEC_MOE2 router=`), so no new stamps.
# Gates: CHAIN_OK, rc=700=0, mmbf=/digest= confirmed from TP_RANK_ENV, chain md5 stable per arm.
set -u
cd /home/rick/Projects/VybForge
H=righty.tail62b3b3.ts.net
for i in 1 2 3; do
  for arm in on off; do
    if [ "$arm" = "on" ]; then v=1; else v=0; fi
    STAMP=mm_${arm}_${i} VYBFORGE_DIGEST=0 VYBFORGE_MMBF16=$v bash scripts/measure_reads.sh 45 2 0 > /tmp/mm_${arm}_$i.txt 2>&1
    echo "== ARM=$arm rep=$i"
    grep -E "SEC STEP|CHAIN_OK|CHAIN_FAIL" /tmp/mm_${arm}_$i.txt | head -3
    LOG=$(grep -oE "log=[^ ]*" /tmp/mm_${arm}_$i.txt | head -1 | cut -d= -f2)
    CH=${LOG%.log}_chain.txt
    timeout 90 ssh -o ConnectTimeout=10 $H "
      echo -n '  mmbf='; grep -oE 'mmbf=[01]' $LOG | head -1 | cut -d= -f2
      grep -E 'SEC KSTAT' $LOG | tail -1 | sed 's/^/  /'
      echo -n '  router_ms_per_layer='; awk '/SEC_MOE2/{split(\$2,a,\"=\"); s+=a[2]; n++} END{if(n>0) printf \"%.2f over %d layers\n\", s/n, n}' $LOG
      echo -n '  moe_total_ms_per_layer='; awk '/SEC_MOE2/{split(\$6,a,\"=\"); s+=a[2]; n++} END{if(n>0) printf \"%.2f\n\", s/n}' $LOG
      echo -n '  rc700='; grep -c 'rc=700' $LOG
      echo -n '  chain_md5='; md5sum $CH | cut -d' ' -f1"
  done
done
echo AB_DONE
