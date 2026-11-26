#!/bin/bash
# Is the ~915 ms per-layer FFN spike a LOG WRITE stall? Same binary, same env, only the log's
# filesystem differs: /tmp (disk-backed) vs /dev/shm (RAM).
#   usage: bash scripts/ab_logfs.sh /tmp/x.log  |  bash scripts/ab_logfs.sh /dev/shm/x.log
set -u
LOG="${1:?log path}"
H=righty.tail62b3b3.ts.net
STAMP=$(date +%s)
CH=/tmp/logfs_${STAMP}_chain.txt
for d in native/host native/glm53 scripts; do rsync -a "$d/" "$H:/srv/models/vybforge/$d/" || exit 9; done
rsync -a native/build/ "$H:/srv/models/vybforge/native/build/" || exit 9
ssh -o ConnectTimeout=8 "$H" "for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done; sleep 1" >/dev/null 2>&1
ssh -o ConnectTimeout=8 "$H" "cd /srv/models/vybforge && (RANK=0 WORLD=1 NLAY=45 NSTEPS=2 \
  VYBFORGE_SERVE_PORT=8097 VYBFORGE_CHAIN_OUT=$CH P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  VYBFORGE_DEQ_NOSYNC=0 VYBFORGE_DEQ_RES=1 VYBFORGE_DIGEST=0 VYBFORGE_VRAM_GB=0 \
  setsid nohup ./scripts/tp_rank.sh > $LOG 2>&1 < /dev/null &)"
for i in $(seq 1 90); do ssh -o ConnectTimeout=5 "$H" "grep -q 'glm_serve listening' $LOG 2>/dev/null" && break; sleep 2; done
IDS="785,1234,4321,111,222,333,444,555,666,777,888,999,1010,1111,1212,1313,1414,1515,1616,1717,1818,1919"
ssh -o ConnectTimeout=8 "$H" "curl -s -m 1800 -X POST 'http://127.0.0.1:8097/v1/generate?ids=$IDS&nsteps=2' > /dev/null; \
  echo '== $LOG'; grep -E 'SEC STEP|CHAIN_OK' $LOG | tail -3; \
  python3 -c \"
import re
rows=[]
for ln in open('$LOG'):
    if ln.startswith('SEC LAYER'):
        d={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)', ln)}; rows.append(d['ffn'])
big=[r for r in rows if r>500]
print('  rows=%d  spikes(>500ms)=%d  mean_ffn=%.0f  max=%d' % (len(rows), len(big), sum(rows)/max(len(rows),1), max(rows) if rows else 0))
\"; for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done"
