#!/bin/bash
# Item-2 re-test in TIMING mode (digest=0): does the shared expert's consumer swap move anything?
#   arm on  = VYBFORGE_SHBF16=1  KDA layers use the resident bf16 copies via mm_bf16
#   arm off = VYBFORGE_SHBF16=0  f64 deq + mm_host at that site
# Both arms carry the SHSPLIT per-call stamps, so the question is answered at the call that owns the
# cost (STEP 42: an aggregate window moves 2x between runs, a per-call stamp does not).
# Gates: CHAIN_OK, rc=700=0, shbf= confirmed from TP_RANK_ENV, chain md5 stable per arm.
set -u
cd /home/rick/Projects/VybForge
H=righty.tail62b3b3.ts.net
for i in 1 2 3; do
  for arm in on off; do
    if [ "$arm" = "on" ]; then v=1; else v=0; fi
    STAMP=t2_${arm}_${i} VYBFORGE_DIGEST=0 VYBFORGE_SHBF16=$v bash scripts/measure_reads.sh 45 2 0 > /tmp/t2_${arm}_$i.txt 2>&1
    echo "== ARM=$arm rep=$i"
    grep -E "SEC STEP|CHAIN_OK|CHAIN_FAIL" /tmp/t2_${arm}_$i.txt | head -3
    LOG=$(grep -oE "log=[^ ]*" /tmp/t2_${arm}_$i.txt | head -1 | cut -d= -f2)
    CH=${LOG%.log}_chain.txt
    timeout 90 ssh -o ConnectTimeout=10 $H "
      echo -n '  shbf='; grep -oE 'shbf=[01]' $LOG | head -1 | cut -d= -f2
      echo -n '  digest='; grep -oE 'digest=[01]' $LOG | head -1 | cut -d= -f2
      grep -E 'SEC KSTAT' $LOG | tail -1 | sed 's/^/  /'
      echo -n '  SHSPLIT per-layer means: '; grep SHSPLIT $LOG | awk -F'[ =]' '{for(i=2;i<=NF;i+=2){s[\$i]+=\$(i+1);n[\$i]++}} END{for(k in s) printf \"%s=%.1f \", k, s[k]/n[k]}'; echo
      echo -n '  rc700='; grep -c 'rc=700' $LOG
      echo -n '  chain_md5='; md5sum $CH | cut -d' ' -f1"
  done
done
echo AB_DONE
