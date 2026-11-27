#!/usr/bin/env bash
# measure_reads.sh -- STEP 1 of the goal: count the bytes a decode actually reads, and the
# effective MB/s, BEFORE optimising anything.
#
# Uses the kernel's own per-process accounting rather than new instrumentation:
#   /proc/<pid>/io  rchar      = bytes requested via read syscalls (page-cache hits included)
#                   read_bytes = bytes that actually came from storage
#                   syscr/syscw = syscall counts
# So one decode of 2 steps gives: bytes/token (rchar/2), disk-resident fraction
# (read_bytes/rchar), and syscalls per tensor read -- the latency signature the goal names.
#
# usage: bash scripts/measure_reads.sh [NLAY] [NSTEPS]
set -u
NLAY="${1:-45}"; NSTEPS="${2:-2}"; VRAM="${3:-0}"
H="righty.tail62b3b3.ts.net"; PORT="${PORT:-8097}"
IDS="${IDS:-785,1234,4321,111,222,333,444,555,666,777,888,999,1010,1111,1212,1313,1414,1515,1616,1717,1818,1919,2020,2121,2323,2424,2525,2626,2727,2828,2929,3030,3131,3232,3333,3434,3535,3636,3737,3838,3939}"
# Step t decodes id = ids[20 + t], and prefill is always ids[0..19], so NSTEPS needs 20+NSTEPS ids.
# The list carries 40 ids and the KV caches are sized sv_CAPT=40 (40 rows): NSTEPS <= 20 is safe.
# PER-RUN paths. Fixed /tmp names meant a poller left over from an earlier run could read a HALF-WRITTEN
# chain file from the run in flight and report CHAIN_DIFFERS on a bit-identical change (it happened).
# Every run now writes its own log and chain; the script prints them so callers can name them.
STAMP="${STAMP:-$(date +%s)}"
LOG=/tmp/mr_${NLAY}_v${VRAM}_${STAMP}.log; CH=/tmp/mr_${NLAY}_v${VRAM}_${STAMP}_chain.txt

ssh -o ConnectTimeout=8 "$H" "for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done; sleep 1" >/dev/null 2>&1

# STAGE THE SOURCE. This script calls tp_rank.sh directly, so it does NOT get the staging that
# tp_pair.sh does -- a run once carried counters in native/glm53 without the matching print in
# native/host and reproduced the old numbers with nothing to show for it. Stage both, plus the PTX.
# EVERY module the engine imports must be staged, not just the two it used to need: a fix in
# native/tensor (the sync wrapper, bulk_dtoh) or native/torchload (tz_read, the weight path) silently did
# not run, and the leg then "validated" the old code. If you touch a module, add it here.
for d in native/host native/glm53 native/tensor native/torchload native/json native/kernels scripts; do
  rsync -a "$d/" "$H:/srv/models/vybforge/$d/" || { echo "   STAGE $d FAILED"; exit 9; }
done
rsync -a native/build/ "$H:/srv/models/vybforge/native/build/" || { echo "   STAGE native/build FAILED"; exit 9; }

echo "== NLAY=$NLAY NSTEPS=$NSTEPS VRAM_GB=$VRAM VRAM_OD=${VYBFORGE_VRAM_OD:-0} VRAM_COPY=${VYBFORGE_VRAM_COPY:-0} on righty (log=$LOG chain=$CH)"
ssh -o ConnectTimeout=8 "$H" "cd /srv/models/vybforge && (RANK=0 WORLD=1 NLAY=$NLAY NSTEPS=$NSTEPS \
  VYBFORGE_SERVE_PORT=$PORT VYBFORGE_CHAIN_OUT=$CH P6_BF16_ATTN=1 P6_BFCACHE_GB="${P6_BFCACHE_GB:-16}" VYBFORGE_DEQ_NOSYNC="${VYBFORGE_DEQ_NOSYNC:-0}" VYBFORGE_DEQ_RES="${VYBFORGE_DEQ_RES:-1}" VYBFORGE_BF16_CHECK="${VYBFORGE_BF16_CHECK:-0}" VYBFORGE_DIGEST="${VYBFORGE_DIGEST:-1}" VYBFORGE_SHBF16="${VYBFORGE_SHBF16:-1}" VYBFORGE_MMBF16="${VYBFORGE_MMBF16:-0}" VYBFORGE_FNBF16="${VYBFORGE_FNBF16:-0}" P6_ECACHE_GB="${P6_ECACHE_GB:-0}" P6_FFNSYNC="${P6_FFNSYNC:-0}" P6_MOEDET="${P6_MOEDET:-0}" P6_FUSED_DEC="${P6_FUSED_DEC:-1}" P6_HTPIN="${P6_HTPIN:-0}" P6_EVT="${P6_EVT:-0}" P6_FPROJ_NOSYNC="${P6_FPROJ_NOSYNC:-0}" VYBFORGE_VRAM_GB=$VRAM VYBFORGE_VRAM_OD="${VYBFORGE_VRAM_OD:-0}" VYBFORGE_VRAM_COPY="${VYBFORGE_VRAM_COPY:-0}" VYBFORGE_RFSKIP="${VYBFORGE_RFSKIP:-1}" VYBFORGE_UKMCACHE="${VYBFORGE_UKMCACHE:-1}" P6_HCACHE_GB="${P6_HCACHE_GB:-1}" VYBFORGE_IDX_REFRESH="${VYBFORGE_IDX_REFRESH:-1}" VYBFORGE_LGCACHE="${VYBFORGE_LGCACHE:-1}" \
  setsid nohup ./scripts/tp_rank.sh > $LOG 2>&1 < /dev/null &)"
for i in $(seq 1 90); do
  ssh -o ConnectTimeout=5 "$H" "grep -q 'glm_serve listening' $LOG 2>/dev/null" && break
  sleep 2
done
echo "   listening"
# ASSERT the knob reached the engine. tp_rank.sh reads VYBFORGE_VRAM_GB; passing VRAM_GB (the
# tp_pair.sh spelling) here is silently ignored and produced a bogus 0-vs-0 A/B once already.
GOTV=$(ssh -o ConnectTimeout=8 "$H" "grep -m1 TP_RANK_ENV $LOG | grep -o 'vram_gb=[0-9]*' | cut -d= -f2")
if [ "${GOTV:-none}" != "$VRAM" ]; then
  echo "   ABORT: asked for vram_gb=$VRAM, engine got '${GOTV:-none}'"
  ssh -o ConnectTimeout=5 "$H" "for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done" >/dev/null 2>&1
  exit 8
fi
echo "   engine vram_gb=$GOTV (verified in TP_RANK_ENV)"
GOTOD=$(ssh -o ConnectTimeout=8 "$H" "grep -m1 TP_RANK_ENV $LOG | grep -o 'vram_od=[0-9]*' | cut -d= -f2")
if [ "${GOTOD:-none}" != "${VYBFORGE_VRAM_OD:-0}" ]; then
  echo "   ABORT: asked for vram_od=${VYBFORGE_VRAM_OD:-0}, engine got '${GOTOD:-none}'"
  ssh -o ConnectTimeout=5 "$H" "for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done" >/dev/null 2>&1
  exit 6
fi
echo "   engine vram_od=$GOTOD (verified in TP_RANK_ENV)"
GOTH=$(ssh -o ConnectTimeout=8 "$H" "grep -m1 TP_RANK_ENV $LOG | grep -o 'hcache_gb=[0-9]*' | cut -d= -f2")
if [ "${GOTH:-none}" != "${P6_HCACHE_GB:-0}" ]; then
  echo "   ABORT: asked for hcache_gb=${P6_HCACHE_GB:-0}, engine got '${GOTH:-none}'"
  ssh -o ConnectTimeout=5 "$H" "for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done" >/dev/null 2>&1
  exit 5
fi
if [ "${P6_HCACHE_GB:-0}" != "0" ]; then
  # NOTE: the engine's RES_HOST_CACHE line is printed inside the /v1/generate handler (all model init is),
  # so it can only be checked AFTER the request. Doing it before the run aborted two good legs.
  echo "   host cache requested: P6_HCACHE_GB=$P6_HCACHE_GB (verified post-run below)"
fi

# snapshot BEFORE, then run, then snapshot immediately (the process must still be alive)
ssh -o ConnectTimeout=8 "$H" "
  rm -f /tmp/mr_before.txt /tmp/mr_after.txt
  PID=\$(pgrep -f 'glm_serve\.vyb' | head -1)
  echo \"   pid=\$PID\"
  cp /proc/\$PID/io /tmp/mr_before.txt
  curl -s -m 1800 -X POST 'http://127.0.0.1:$PORT/v1/generate?ids=$IDS&nsteps=$NSTEPS' > /tmp/mr_resp.json
  echo \"   curl rc=\$?\"
  if ! cp /proc/\$PID/io /tmp/mr_after.txt 2>/dev/null; then
    echo '   ABORT: process exited before the after-snapshot; rchar/read_bytes UNMEASURED'
    echo '   (a stale /tmp file from an earlier run is exactly how a bogus zero-delta happens)'
    for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done
    exit 7
  fi
  echo '--- io delta:'
  python3 -c \"
b={}; a={}
for ln in open('/tmp/mr_before.txt'):
    k,v=ln.split(':'); b[k]=int(v)
for ln in open('/tmp/mr_after.txt'):
    k,v=ln.split(':'); a[k]=int(v)
d={k:a[k]-b[k] for k in b}
st=$NSTEPS
print('  rchar      %14d bytes  = %.2f GB  = %.3f GB/token' % (d['rchar'], d['rchar']/1e9, d['rchar']/1e9/st))
print('  read_bytes %14d bytes  = %.2f GB  (%.1f%% of rchar came from storage)' % (d['read_bytes'], d['read_bytes']/1e9, 100.0*d['read_bytes']/max(d['rchar'],1)))
print('  syscr      %14d reads  = %.0f per token' % (d['syscr'], d['syscr']/st))
print('  mean read  %14.0f bytes/read' % (d['rchar']/max(d['syscr'],1)))
\"
  grep -E 'SEC stageS' $LOG | tail -2
  grep -m1 'RES_HOST_CACHE' $LOG || echo '   NOTE: no RES_HOST_CACHE line (P6_HCACHE_GB did not engage)'
  grep -E 'SEC STEP|CHAIN_OK|CHAIN_FAIL' $LOG | tail -3
  for p in \$(pgrep -f 'glm_serve\.vyb'); do kill -9 \$p; done
"
