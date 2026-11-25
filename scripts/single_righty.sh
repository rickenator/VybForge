#!/usr/bin/env bash
# single_righty.sh -- run ONE NLAY-layer decode on RIGHTY ALONE and print the timing lines.
#
# WHY THIS EXISTS: lefty's local NVMe measures 6.1 ms per 4K read against righty's 0.93 ms, and
# 916 MB/s sequential against 2.9 GB/s, on the same drive model. The engine does a per-tensor
# gx_read per layer per token, so a decode step is essentially a disk benchmark -- which means any
# measurement that includes lefty is measuring lefty's disk. Righty alone reproduces the healthy
# round-251 numbers (NLAY=6: 1050 ms), so this is the harness to believe until lefty's drive is
# checked. Pair numbers stay relative-only.
#
# usage: bash scripts/single_righty.sh [NLAY] [NSTEPS] [STAMP]
#   NLAY     layers to decode (default 6)
#   NSTEPS   decode steps (default 2)
#   STAMP    artifact name (default r_adhoc_<nlay>)
set -u
NLAY="${1:-6}"; NSTEPS="${2:-2}"; STAMP="${3:-r_adhoc_${NLAY}}"
PORT="${PORT:-8099}"; H="righty.tail62b3b3.ts.net"
# The engine requires the full prompt width; ids=1,2,3 returns "CHAIN_FAIL ids 3" and curl sees
# rc=52 (empty reply). This is the same id list tp_pair.sh uses.
IDS="785,1234,4321,111,222,333,444,555,666,777,888,999,1010,1111,1212,1313,1414,1515,1616,1717,1818,1919"
LOG="/tmp/r_${STAMP}.log"; CH="/tmp/r_${STAMP}_chain.txt"

# Clear any rank left over from a killed run -- a stale rank holds device memory and makes the
# next run's numbers meaningless. Kill by PID, never by a pattern that matches your own shell.
ssh -o ConnectTimeout=8 "$H" "for p in \$(ps -eo pid,cmd | grep 'glm_serve\.vyb' | grep -v grep | awk '{print \$1}'); do kill -9 \$p; done; sleep 1" >/dev/null 2>&1

echo "== righty only: NLAY=$NLAY NSTEPS=$NSTEPS port=$PORT"
ssh -o ConnectTimeout=8 "$H" "cd /srv/models/vybforge && (RANK=0 WORLD=1 NLAY=$NLAY NSTEPS=$NSTEPS \
  VYBFORGE_SERVE_PORT=$PORT VYBFORGE_CHAIN_OUT=$CH \
  P6_BF16_ATTN=${P6_BF16_ATTN:-1} P6_BFCACHE_GB=${P6_BFCACHE_GB:-16} \
  P6_DEVRMS=${P6_DEVRMS:-0} \
  VRAM_GB=${VRAM_GB:-0} GX_DIR=${GX_DIR:-/srv/models/glm53-checkpoint} \
  setsid nohup ./scripts/tp_rank.sh > $LOG 2>&1 < /dev/null &)"
for i in $(seq 1 90); do
  ssh -o ConnectTimeout=5 "$H" "grep -q 'glm_serve listening' $LOG 2>/dev/null" && break
  sleep 2
done
echo "   listening"
ssh -o ConnectTimeout=8 "$H" "curl -s -m 900 -X POST 'http://127.0.0.1:$PORT/v1/generate?ids=$IDS&nsteps=$NSTEPS' > /tmp/r_${STAMP}_resp.json; echo \"   curl rc=\$?\""
ssh -o ConnectTimeout=8 "$H" "grep -E 'SEC STEP|SEC steppre|SEC steplayers|CHAIN_OK|CHAIN_FAIL' $LOG | tail -8; echo '   --- chain:'; grep -c 'sum=' $CH 2>/dev/null"
