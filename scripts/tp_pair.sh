#!/usr/bin/env bash
# tp_pair.sh -- the TP=2 expert-parallel gate on lefty + righty.
#
# TWO MODES, both 45 layers, both driven at /v1/generate?ids=..&nsteps=1 with P6_LOGITS=1:
#   MODE=single  world=1 on lefty alone  -> the BASELINE logits (no network at all)
#   MODE=pair    world=2 on both Sparks  -> rank0 [0,144) + rank1 [144,288), all-reduced per layer
# Then: MODE=gate compares whatever is collected under artifacts/tp2/<stamp>/.
#
# WHY rank 0 is the only curl: lefty is THE endpoint and rank 0 owns the control flow. It pushes the
# identical request to rank 1 over the 192.168.192.x rail before starting its own pass, so rank 1 is a
# pure compute donor with no HTTP client of its own. Both ranks then run the same forward and meet in
# the per-layer all-reduce (each enters it only while running its own pass, which is why the push has to
# exist at all -- an idle rank 1 would block rank 0 in the first collective forever).
#
# Addresses: orchestration ssh goes by the TAILSCALE NAME (Rick's rule), not the LAN alias and never a
# raw LAN IP (raw IPs skip ~/.ssh/config's IdentityFile and fail intermittently with 255); the NCCL rendezvous is lefty's
# RoCE address 192.168.192.1, reachable from righty and from nowhere else; NCCL needs BOTH
# NCCL_IB_HCA and NCCL_SOCKET_IFNAME or the TCP bootstrap can pick righty's Wi-Fi and the ranks
# never meet. Endpoint is /v1/generate -- /v1/chat/completions returns 404 WITHOUT running the
# model, which once cost several rounds misdiagnosed as a network hang.
#
# Usage:  scripts/tp_pair.sh single|pair|gate [NLAY] [NSTEPS] [STAMP]
set -u

# Serialize benchmark jobs launched from this host. Each job owns its own ranks.
LOCK=/tmp/vybforge_tppair.lock
exec 8>"$LOCK"
if ! flock -n 8; then
  echo "ABORT: another tp_pair.sh job holds $LOCK (one pair job at a time)"
  exit 3
fi

MODE="${1:-pair}"
NLAY="${2:-45}"
NSTEPS="${3:-2}"
STAMP="${4:-$(date +%Y%m%d-%H%M%S)}"
# Step t decodes ids[20+t] and prefill is always ids[0..19], so NSTEPS needs 20+N ids (KV caches: 40 rows).
IDS="${IDS:-785,1234,4321,111,222,333,444,555,666,777,888,999,1010,1111,1212,1313,1414,1515,1616,1717,1818,1919,2020,2121,2323,2424,2525,2626,2727,2828,2929,3030,3131,3232,3333,3434,3535,3636,3737,3838,3939}"
HTTP0=18660
HTTP1=18661
TPPORT=18460
# Orchestration ssh goes by the TAILSCALE NAME (Rick's rule) -- stable across LAN/DHCP changes, and
# never a raw IP (raw IPs bypass ~/.ssh/config's IdentityFile and fail intermittently with 255).
# Inter-node DATA (the prompt push, NCCL/NCCL rendezvous, any rsync) rides the RoCE rail instead:
# 192.168.192.1 = lefty, 192.168.192.2 = righty.
TS_L=lefty.tail62b3b3.ts.net
TS_R=righty.tail62b3b3.ts.net
TS_L_ROCE=192.168.192.1
TS_R_ROCE=192.168.192.2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/artifacts/tp2/$STAMP"

say() { echo "== $*"; }

# Only signal a rank launched by this invocation.
RUN_OWNER="vybforge-pair-$$-$RANDOM-$RANDOM"
declare -a OWNED_HOSTS=()

check_gpu_idle() {
  local host pid_list
  for host in "$@"; do
    if ! pid_list=$(ssh -o ConnectTimeout=5 "$host" \
      'nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits'); then
      echo "ABORT: cannot inspect GPU compute processes on $host" >&2
      return 1
    fi
    if [[ -n "${pid_list//[[:space:]]/}" ]]; then
      echo "ABORT: GPU compute processes on $host: $pid_list" >&2
      return 1
    fi
  done
}

check_rank_idle() {
  local host
  for host in "$@"; do
    if ! ssh -o ConnectTimeout=5 "$host" \
      'pgrep -f "[g]lm_serve[.]vyb" >/dev/null; case $? in 1) exit 0 ;; *) exit 1 ;; esac'; then
      echo "ABORT: cannot confirm there is no running GLM rank on $host" >&2
      return 1
    fi
    if ! ssh -o ConnectTimeout=5 "$host" \
      'pgrep -x tensorfold >/dev/null; case $? in 1) exit 0 ;; *) exit 1 ;; esac'; then
      echo "ABORT: cannot confirm there is no running TensorFold process on $host" >&2
      return 1
    fi
  done
}

cleanup_ranks() {
  local rank host cleanup quoted_cleanup
  cleanup='
    pid_file=$1
    owner=$2
    [[ -f "$pid_file" ]] || exit 0
    read -r pid < "$pid_file" || exit 1
    case "$pid" in ""|*[!0-9]*) exit 1 ;; esac
    (( pid > 1 )) || exit 1
    owned() { grep -Fzxq -- "VYBFORGE_PAIR_OWNER=$owner" "/proc/$pid/environ" 2>/dev/null; }
    if owned; then
      kill -TERM "$pid" 2>/dev/null || exit 0
      for ((i=0; i<20; i++)); do
        owned || break
        sleep 0.1
      done
      if owned; then kill -KILL "$pid" 2>/dev/null || exit 0; fi
    fi
    rm -f -- "$pid_file"
  '
  printf -v quoted_cleanup '%q' "$cleanup"
  for rank in "${!OWNED_HOSTS[@]}"; do
    host="${OWNED_HOSTS[$rank]}"
    ssh -o ConnectTimeout=5 "$host" "bash -c $quoted_cleanup bash /tmp/$RUN_OWNER.rank$rank.pid $RUN_OWNER" ||
      echo "Could not clean up owned rank $rank on $host" >&2
  done
}
trap cleanup_ranks EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

stage() {
  local host d
  if [ ! -s "$ROOT/native/exl3/map.bin" ]; then
    echo "STAGE missing native/exl3/map.bin" >&2
    return 1
  fi
  for d in gemm bf16 exl3 exl3dq layer; do
    if [ ! -s "$ROOT/native/build/$d.ptx" ]; then
      echo "STAGE missing native/build/$d.ptx (build glm53-ptx)" >&2
      return 1
    fi
  done
  if [[ "${P6_GPU_SHARED:-0}" = 1 || "${P6_MOE_HC_PACKED:-0}" = 1 || "${P6_ATTN_HC_APPLY_GPU:-0}" = 1 || "${P6_KDA_HC_DEVICE_PREP:-0}" = 1 ]] && [ ! -s "$ROOT/native/build/glm_shared_ffn.ptx" ]; then
    echo "STAGE missing native/build/glm_shared_ffn.ptx" >&2
    return 1
  fi
  if [ "${P6_DFFN_COMPACT_TILE:-0}" = 1 ] && [ ! -s "$ROOT/native/build/exl3mv_compact.ptx" ]; then
    echo "STAGE missing native/build/exl3mv_compact.ptx" >&2
    return 1
  fi
  say "staging runner, engine and PTX"
  for host in "$TS_L" "$TS_R"; do
    # native/out stores the checkpoint index cache.
    ssh -o ConnectTimeout=8 "$host" 'mkdir -p /srv/models/vybforge/native/out /srv/models/vybforge/native/exl3' || return 1
    rsync -ac "$ROOT/native/exl3/map.bin" "$host:/srv/models/vybforge/native/exl3/map.bin" || {
      echo "STAGE $host EXL3 map failed" >&2
      return 1
    }
    for d in native/host native/glm53 native/tensor native/json native/torchload native/kernels scripts; do
      rsync -a "$ROOT/$d/" "$host:/srv/models/vybforge/$d/" || {
        echo "STAGE $host $d failed" >&2
        return 1
      }
    done
    # Exclude the local cubins and object files. The runner loads PTX by name.
    rsync -a --include='*.ptx' --exclude='*' "$ROOT/native/build/" "$host:/srv/models/vybforge/native/build/" || {
      echo "STAGE $host PTX failed" >&2
      return 1
    }
    ssh -o ConnectTimeout=8 "$host" 'md5sum /srv/models/vybforge/native/host/glm_serve.vyb' || return 1
  done
  # Both ranks use the same checkpoint directory embedded in the cache stamp.
  if ! ssh -o ConnectTimeout=8 "$TS_R" 'test -s /srv/models/vybforge/native/out/gx_tabs.cache'; then
    if ssh -o ConnectTimeout=8 "$TS_L" 'test -s /srv/models/vybforge/native/out/gx_tabs.cache' &&
      scp -q "$TS_L":/srv/models/vybforge/native/out/gx_tabs.cache "$TS_R":/srv/models/vybforge/native/out/gx_tabs.cache; then
      echo "   seeded righty tab cache from lefty"
    fi
  fi
  return 0
}

start_rank() {   # $1=host $2=rank $3=world $4=http $5=log
  # `timeout` because a detached launch can leave the ssh channel open after the remote shell
  # has already exited (seen: ssh sat for 11 min while the rank ran fine and listened). The rank
  # is verified by its listener, not by this call's exit status.
  local H=$1 R=$2 W=$3 P=$4 LOG=$5
  local PUSH="" EC="" CAPTURE=""
  if [ "${GATE_FULL:-0}" = 1 ]; then
    CAPTURE="VYBFORGE_GATE_OUT=/tmp/$RUN_OWNER.rank$R.numeric"
    if [ "${GATE_ROLLBACK:-0}" = 1 ]; then CAPTURE="$CAPTURE VYBFORGE_GATE_ROLLBACK=1"; fi
  fi
  if [ "${PREFILL_TRACE:-0}" = 1 ]; then
    CAPTURE="$CAPTURE VYBFORGE_PREFILL_TRACE=/tmp/$RUN_OWNER.rank$R.prefill"
  fi
  if [ "$R" = "0" ] && [ "$W" != "1" ]; then PUSH="VYBFORGE_TP_HTTP_PEER=$TS_R_ROCE VYBFORGE_TP_HTTP_PORT=$HTTP1"; fi
  # Expert residency (round 232): P6_ECACHE_GB keeps the routed-expert packed bytes in HOST RAM, keyed
  # per (layer, expert, slot). It defaults OFF in the engine, which is why every step in rounds 226-231
  # re-read its experts from disk -- the 88/87 GB per-node budget exists precisely to hold each rank's
  # half (~82 GB) and was never being used. Set ECACHE_GB=0 to reproduce the streaming numbers.
  # P6_ECACHE_GB=82 (host-RAM expert cache) USED TO BE THE PAIR DEFAULT AND IT IS WRONG: at NLAY=6 the
  # pair returned EXACTLY-ZERO aggregates for l4s0/l5s0/l5s1 while single was fine, and with
  # ECACHE_GB=0 the pair is BIT-IDENTICAL to single on all 12 rows (worst 0.00e+00) and FASTER
  # (2985 vs 3075 ms). A host-RAM cache that both corrupts a subset of layers and slows them down has
  # no defence. Default 0 on BOTH sides from now on -- and always run the single reference with the
  # same ECACHE_GB, or the gate measures a configuration difference. Evidence:
  # artifacts/tp2/m2c_pair6_nobf16 (82) vs m2d_pair6_ec0 (0).
  # NOTE the input names are deliberately permissive: tp_pair.sh has always taken ECACHE_GB / VRAM_GB /
  # EP_CONTIG, while the engine knobs they set are P6_ECACHE_GB / VYBFORGE_VRAM_GB / VYBFORGE_EP_CONTIG.
  # Setting the ENGINE name on this script's command line used to be silently ignored (a run that "tested
  # the expert cache" with P6_ECACHE_GB=40 ran with it at 0). Both spellings now work; TP_RANK_ENV in the
  # log is the authority on what the engine actually got.
  if [ "$W" = "1" ]; then EC="P6_ECACHE_GB=${ECACHE_GB:-${P6_ECACHE_GB:-0}}"; else EC="P6_ECACHE_GB=${ECACHE_GB:-${P6_ECACHE_GB:-0}}"; fi
  # Owner layout must reach the ENGINE: tp_rank.sh only sees what this launch line forwards.
  local CT="VYBFORGE_EP_CONTIG=${EP_CONTIG:-${VYBFORGE_EP_CONTIG:-0}}"
  # VRAM residency of the owned expert trellises (round 234); 0 = streaming path.
  local VR="VYBFORGE_VRAM_GB=${VRAM_GB:-${VYBFORGE_VRAM_GB:-0}}"
  # M0 experiment passthrough: 1 = drop the five blocking syncs inside one fused projection
  # (default stream is already ordered). Measured A/B; arithmetic unchanged.
  local NS="P6_KDA_GRAPH=${P6_KDA_GRAPH:-0} P6_KDA_HC_DEVICE_PREP=${P6_KDA_HC_DEVICE_PREP:-0} P6_ATTN_HC_APPLY_GPU=${P6_ATTN_HC_APPLY_GPU:-0} P6_ATTN_HC_CACHE=${P6_ATTN_HC_CACHE:-0} P6_DFFN_COMPACT_TILE=${P6_DFFN_COMPACT_TILE:-0} P6_MOE_HC_DEVICE_PREP=${P6_MOE_HC_DEVICE_PREP:-0} P6_MOE_HC_PACKED=${P6_MOE_HC_PACKED:-0} P6_SLAB_DONTNEED=${P6_SLAB_DONTNEED:-0} P6_HOST_EMBED=${P6_HOST_EMBED:-0} P6_LAYER_PROFILE=${P6_LAYER_PROFILE:-0} P6_GPU_SHARED=${P6_GPU_SHARED:-0} P6_GPU_MOE_REUSE=${P6_GPU_MOE_REUSE:-0} P6_MOE_RESIDENT_META=${P6_MOE_RESIDENT_META:-0} P6_MOE_HC_CACHE=${P6_MOE_HC_CACHE:-0} P6_GPU_MOE_HC=${P6_GPU_MOE_HC:-0} P6_GPU_ROUTE_FFN=${P6_GPU_ROUTE_FFN:-0} P6_GPU_ROUTE=${P6_GPU_ROUTE:-0} P6_TP_ASYNC=${P6_TP_ASYNC:-0} P6_GPU_DSA_MLA=${P6_GPU_DSA_MLA:-0} P6_DSA_PROJ_BUNDLE=${P6_DSA_PROJ_BUNDLE:-0} P6_DSA_PAIR_MLA=${P6_DSA_PAIR_MLA:-0} P6_DSA_OUTPUT_DEVICE=${P6_DSA_OUTPUT_DEVICE:-0} P6_GPU_KDA=${P6_GPU_KDA:-0} P6_KDA_PROJ_DEVICE=${P6_KDA_PROJ_DEVICE:-0} P6_KDA_OUTPUT_DEVICE=${P6_KDA_OUTPUT_DEVICE:-0} P6_KDA_GATE_DEVICE=${P6_KDA_GATE_DEVICE:-0} P6_KDA_DECAY_DEVICE=${P6_KDA_DECAY_DEVICE:-0} P6_KDA_BETA_DEVICE=${P6_KDA_BETA_DEVICE:-0} P6_KDA_PAIR_PROJ=${P6_KDA_PAIR_PROJ:-0} P6_GPU_TARGET_HEAD=${P6_GPU_TARGET_HEAD:-0} P6_DEVFFN_LAYER=${P6_DEVFFN_LAYER:-} P6_DFFN_GRAPH=${P6_DFFN_GRAPH:-0} P6_DFFN_GRAPH_ASYNC=${P6_DFFN_GRAPH_ASYNC:-0} P6_DFFN_TABLE_CACHE=${P6_DFFN_TABLE_CACHE:-0} P6_FPROJ_NOSYNC=${P6_FPROJ_NOSYNC:-1} P6_MOE_BATCH=${P6_MOE_BATCH:-0} P6_EVT=${P6_EVT:-0} P6_FFNSYNC=${P6_FFNSYNC:-0}"
  local FG="P6_FUSED_GATE=${P6_FUSED_GATE:-1} P6_FUSED_ONLY=${P6_FUSED_ONLY:-1} P6_FUSED_USE=${P6_FUSED_USE:-1}"
  local BF="P6_BF16_ATTN=${P6_BF16_ATTN:-0} P6_BFCACHE_GB=${P6_BFCACHE_GB:-0}"
  # Ref-vs-A-vs-B mode for the four small KDA GEMM inputs (VYBFORGE_BF16_CHECK=1). Verification only:
  # it pays the f64 deq calls the flat cache removes, so its timings are NOT serving timings.
  local BC="VYBFORGE_BF16_CHECK=${BF16_CHECK:-0}"
  # Serving-mode knobs: VYBFORGE_SERVE_DUMP=0 drops the per-step d-dump strings and VYBFORGE_DIGEST=0 drops the
  # per-layer digests. BOTH are gate artifacts, not product -- but the chain gate needs them, so a timing run
  # with them off is not gateable and must be reported as a serving-mode number only.
  local DO="VYBFORGE_SERVE_DUMP=${SERVE_DUMP:-1} VYBFORGE_DIGEST=${DIGEST:-1} VYBFORGE_IDX_REFRESH=${IDX_REFRESH:-1}"
  # Post-STEP-87 knobs. Full coverage on the pair is the EAGER slab (VRAM_OD=0); the rest default on in
  # tp_rank.sh and are forwarded so a pair A/B can turn any of them off.
  local OD="VYBFORGE_WALL=${WALL:-0} VYBFORGE_VRAM_OD=${VRAM_OD:-0} VYBFORGE_VRAM_COPY=${VRAM_COPY:-0} VYBFORGE_RFSKIP=${RFSKIP:-1} VYBFORGE_UKMCACHE=${UKMCACHE:-1} P6_HCACHE_GB=${HCACHE_GB:-1} VYBFORGE_LGCACHE=${LGCACHE:-1} VYBFORGE_OWNER_FILE=${OWNER_FILE:-} VYBFORGE_ATTN_SPLIT=${ATTN_SPLIT:-0} VYBFORGE_SH_SPLIT=${SH_SPLIT:-0} VYBFORGE_RTDG=${RTDG:-0} VYBFORGE_DSYNC=${DSYNC:-0} VYBFORGE_DECODE_R=${DECODE_R:-1} VYB_STR_STATS=${STR_STATS:-} VYB_STR_DUMP=${STR_DUMP:-} VYB_POOL_CAP_MB=${POOL_CAP_MB:-} VYBFORGE_MEM_TRACE=${MEM_TRACE:-0} VYBFORGE_RSSPH=${RSSPH:-0} VYBFORGE_SLICE=${SLICE:-0} SKIP_MTP=${SKIP_MTP:-1} VYBFORGE_SKIP_MTP=${VYBFORGE_SKIP_MTP:-${SKIP_MTP:-1}} MTP_STAGE_N=${MTP_STAGE_N:-19} VYB_ALLOC_TRACE=${ALLOC_TRACE:-} VYB_NORECLAIM=${NORECLAIM:-} MALLOC_TRIM_THRESHOLD_=${TRIM_THRESHOLD:-} MALLOC_ARENA_MAX=${ARENA_MAX:-}"
  # WHERE THE WEIGHTS COME FROM. Default is the engine's own default, an NFS4 export at 45 MB/s
  # (192.168.1.253:/usr/export -> /mnt/apex) that the 164 GB checkpoint lives on. That is the single
  # biggest performance variable in this project: measured 20 s steps when the slab's pages are cached
  # and 400 s steps when they are not, and every 5x "machine variance" sample is that cache state.
  # Both nodes now carry a LOCAL copy at /srv/models/glm53-checkpoint (righty's pre-existing, lefty's
  # rsynced over the 192.168.192.x rail at ~280 MB/s); set GX_DIR to it to take the network out.
  local GD=""
  if [ -n "${GX_DIR:-}" ]; then printf -v GD 'VYBFORGE_GX_DIR=%q' "$GX_DIR"; fi
  local toolchain=""
  if [ -n "${TP_VYB_DIR:-}" ]; then
    printf -v toolchain 'TP_VYB_DIR=%q TP_VYB_SHA256=%q' "$TP_VYB_DIR" "$TP_VYB_SHA256"
  fi
  local runner quoted_runner
  runner='set -e; printf "%s\n" "$$" > "$1"; exec ./scripts/tp_rank.sh'
  printf -v quoted_runner '%q' "$runner"
  OWNED_HOSTS[$R]=$H
  timeout 25 ssh -n -o ConnectTimeout=8 "$H" "cd /srv/models/vybforge || exit 1; RANK=$R WORLD=$W NLAY=$NLAY VYBFORGE_SERVE_PORT=$P VYBFORGE_TP_PORT=$TPPORT VYBFORGE_CHAIN_OUT=/tmp/$RUN_OWNER.rank$R.chain VYBFORGE_PAIR_OWNER=$RUN_OWNER $PUSH $EC $CT $VR $NS $FG $BF $BC $DO $OD $GD $CAPTURE $toolchain nohup setsid bash -c $quoted_runner bash /tmp/$RUN_OWNER.rank$R.pid > '$LOG' 2>&1 < /dev/null &" || return 1
  echo "   rank $R ($H) launched, log $LOG"
}

wait_listen() {  # $1=host $2=log $3=label
  local H=$1 LOG=$2 LBL=$3 i
  for i in $(seq 1 150); do
    if ssh -o ConnectTimeout=5 "$H" "grep -q 'glm_serve listening' $LOG 2>/dev/null"; then
      echo "   $LBL listening after ~$((i*2))s"; return 0
    fi
    if ssh -o ConnectTimeout=5 "$H" "grep -q 'CHAIN_FAIL\|TP_FAIL\|Segmentation' $LOG 2>/dev/null"; then
      echo "   $LBL DIED: $(ssh -o ConnectTimeout=5 "$H" "tail -3 $LOG" | tr '\n' ' ')"; return 1
    fi
    sleep 2
  done
  echo "   $LBL NEVER LISTENED"; return 1
}

do_single() {
  check_gpu_idle "$TS_L" && check_rank_idle "$TS_L" "$TS_R" || return 1
  mkdir -p "$OUT" || return 1
  stage || return 1
  check_gpu_idle "$TS_L" && check_rank_idle "$TS_L" "$TS_R" || return 1
  say "mode single: world=1 on lefty (baseline; the network is never touched)"
  start_rank "$TS_L" 0 1 "$HTTP0" /tmp/tp2_single.log || return 1
  wait_listen "$TS_L" /tmp/tp2_single.log rank0 || return 1
  say "request: nlayers=$NLAY nsteps=$NSTEPS (this is the whole 45-layer pass)"
  ssh -o ConnectTimeout=8 "$TS_L" "curl -s -m 2400 -X POST 'http://127.0.0.1:$HTTP0/v1/generate?ids=$IDS&nsteps=$NSTEPS${EXTRA_Q:+&$EXTRA_Q}' > /tmp/tp2_single_resp.json; echo \"   rc=\$? resp=\$(head -c 100 /tmp/tp2_single_resp.json)\""
  ssh -o ConnectTimeout=8 "$TS_L" 'grep -E "^LOGITS |LOGITS_SUM|CHAIN_OK|CHAIN_FAIL|TP_RANK|TP_COMM" /tmp/tp2_single.log > /tmp/tp2_single_logits.txt; wc -l < /tmp/tp2_single_logits.txt'
  scp -q "$TS_L":/tmp/tp2_single_logits.txt "$OUT/single_logits.txt"
  scp -q "$TS_L":/tmp/tp2_single.log "$OUT/single.log"
  scp -q "$TS_L:/tmp/$RUN_OWNER.rank0.chain" "$OUT/single_chain.txt" 2>/dev/null || echo "   (no chain file)"
  # THE LAUNCHER'S EXIT CODE IS NOT THE RUN'S HEALTH. A rank that dies mid-step (CHAIN_FAIL, an
  # rc=700 fault, a `return 11` guard) still leaves curl exit 0 and a response body behind, and this
  # script used to return 0 for it -- which reads as a green run in any chained command. The engine's
  # own CHAIN_OK line is the authority; require it, and say what happened when it is missing.
  # CHAIN_OK IS PRINTED UNCONDITIONALLY -- it says the loop completed, not that the numbers are sane.
  # A saturated digest (9223372036854775807 = INT64_MAX) means the stream went inf/NaN, which is exactly
  # how the DSA-FFN swap announced itself in round 250: a "1.87x faster" run whose DSA layer digests were
  # all INT64_MAX. Treat a saturated aggregate as a failed run.
  if [ -f "$OUT/single_chain.txt" ] && grep -q "9223372036854775807" "$OUT/single_chain.txt"; then
    echo "   RUN FAILED: saturated digest in $OUT/single_chain.txt (inf/NaN in the stream)"
    say "collected $OUT/single_logits.txt (FAILED run)"
    return 1
  fi
  if ! grep -q "^CHAIN_OK" "$OUT/single.log" 2>/dev/null; then
    echo "   RUN FAILED: no CHAIN_OK in $OUT/single.log"
    grep -E "CHAIN_FAIL|EXL3FAIL|MMSYNC|FDEC_FAIL|Segmentation" "$OUT/single.log" | tail -3 | sed 's/^/      /'
    say "collected $OUT/single_logits.txt (FAILED run)"
    return 1
  fi
  say "collected $OUT/single_logits.txt"
}

run_pair_bench() {
  local client=$1 workload=$2 mode=$3 quoted_client remote_trace rc=0
  printf -v quoted_client '%q' "$client"
  remote_trace="/tmp/$RUN_OWNER.bench.json"
  ssh -o ConnectTimeout=8 "$TS_L" "VYBFORGE_BENCH_WORKLOAD=$workload VYBFORGE_BENCH_MODE=$mode VYBFORGE_BENCH_PORT=$HTTP0 VYBFORGE_BENCH_TRACE=$remote_trace $quoted_client" >"$OUT/client.log" 2>&1 || rc=$?
  scp -q "$TS_L:$remote_trace" "$OUT/bench.json" || rc=1
  cat "$OUT/client.log"
  return "$rc"
}

do_pair() {
  local workload="${BENCH_WORKLOAD:-}" client="${BENCH_CLIENT:-/srv/models/vybforge/glm_bench}"
  local finish="^CHAIN_OK" client_rc=0 quoted_client mode="${BENCH_MODE:-greedy}"
  local MEM_TRACE="${MEM_TRACE:-0}" expect_warm_reuse=1
  if [[ "${P6_MOE_HC_DEVICE_PREP:-0}" = 1 && "${P6_MOE_HC_PACKED:-0}" != 1 ]]; then
    echo "P6_MOE_HC_DEVICE_PREP requires P6_MOE_HC_PACKED=1" >&2
    return 1
  fi
  if [ "${P6_GPU_MOE_REUSE:-0}" = 1 ] &&
    [[ "${P6_GPU_ROUTE:-0}" != 1 || "${P6_GPU_ROUTE_FFN:-0}" != 1 || "${P6_GPU_SHARED:-0}" != 1 ]]; then
    echo "P6_GPU_MOE_REUSE requires GPU routing, the resident routed FFN, and the GPU shared expert" >&2
    return 1
  fi
  if [[ "${P6_DFFN_GRAPH_ASYNC:-0}" = 1 && "${P6_DFFN_GRAPH:-0}" != 1 ]]; then
    echo "P6_DFFN_GRAPH_ASYNC requires P6_DFFN_GRAPH=1" >&2
    return 1
  fi
  if [[ -n "$workload" || "${GATE_FULL:-0}" = 1 ]]; then MEM_TRACE=1; fi
  if [ "${PREFILL_TRACE:-0}" = 1 ] && [ -z "$workload" ]; then
    echo "PREFILL_TRACE requires a streaming benchmark workload" >&2
    return 1
  fi
  if [ -n "$workload" ]; then
    if [[ "$workload" != code && "$workload" != math ]] || [ "$NLAY" != 45 ]; then
      echo "BENCH_WORKLOAD requires code or math and all 45 layers" >&2
      return 1
    fi
    printf -v quoted_client '%q' "$client"
    ssh -o ConnectTimeout=5 "$TS_L" "test -x $quoted_client" || { echo "Lefty is missing the benchmark client" >&2; return 1; }
    # Benchmark the streaming path without teacher-forced verification work.
    SERVE_DUMP=0
    DIGEST=0
    IDX_REFRESH=0
    case "$mode" in
      greedy) finish="^GREEDY_OK" ;;
      speculative)
        if [[ "${P6_GPU_KDA:-0}" != 1 || "${P6_GPU_DSA_MLA:-0}" != 1 || "${P6_GPU_TARGET_HEAD:-0}" != 1 ]]; then
          echo "Speculative benchmarking requires device KDA, DSA, and target head" >&2
          return 1
        fi
        finish="^SPECULATIVE_OK "
        ;;
      *) echo "BENCH_MODE must be greedy or speculative" >&2; return 1 ;;
    esac
  fi
  if [ "${GATE_FULL:-0}" = 1 ]; then
    if [[ -n "$workload" || "$NLAY" != 45 || "$NSTEPS" != 2 ]]; then
      echo "GATE_FULL requires 45 layers, two teacher-forced steps, and BENCH_WORKLOAD unset" >&2
      return 1
    fi
    if [[ "${DECODE_R:-1}" != 1 && "${DECODE_R:-1}" != 2 ]]; then
      echo "GATE_FULL requires DECODE_R=1 or DECODE_R=2" >&2
      return 1
    fi
    if [ "${DECODE_R:-1}" = 2 ] && [[ "${P6_GPU_KDA:-0}" != 1 || "${P6_GPU_DSA_MLA:-0}" != 1 ]]; then
      echo "The two-row numerical gate requires P6_GPU_KDA=1 and P6_GPU_DSA_MLA=1" >&2
      return 1
    fi
    # A two-row capture on its own enters the stack only once. The
    # rollback gate enters it again and still has to prove warm reuse.
    if [[ "${DECODE_R:-1}" = 2 && "${GATE_ROLLBACK:-0}" != 1 ]]; then
      expect_warm_reuse=0
    fi
    SERVE_DUMP=0
    IDX_REFRESH=0
  fi
  check_gpu_idle "$TS_L" "$TS_R" && check_rank_idle "$TS_L" "$TS_R" || return 1
  mkdir -p "$OUT" || return 1
  stage || return 1
  check_gpu_idle "$TS_L" "$TS_R" && check_rank_idle "$TS_L" "$TS_R" || return 1
  # The split is per-expert: with OWNER_FILE set it is the census table (NOT contiguous ranges), without it the
  # parity split (e % world). Say which, or the banner claims a range split that is not what runs.
  SPLIT="parity (e % world)"
  [ -n "${OWNER_FILE:-}" ] && SPLIT="table ${OWNER_FILE}"
  say "mode pair: rank0 on lefty (http $HTTP0) + rank1 on righty (http $HTTP1), tp port $TPPORT, expert split: $SPLIT"
  # PER-RUN remote log names. The old fixed /tmp/tp2_rank0.log is shared by every process on the node: when two
  # agents run pair jobs, one overwrites the other's log mid-run and the collected artifact belongs to neither.
  RLOG0="/tmp/$RUN_OWNER.rank0.log"
  RLOG1="/tmp/$RUN_OWNER.rank1.log"
  # rank 1 first: it connects to rank 0's rendezvous, so an early client cannot deadlock a later server
  start_rank "$TS_R" 1 2 "$HTTP1" "$RLOG1" || return 1
  start_rank "$TS_L" 0 2 "$HTTP0" "$RLOG0" || return 1
  local ready=1
  wait_listen "$TS_L" "$RLOG0" rank0 || ready=0
  wait_listen "$TS_R" "$RLOG1" rank1 || ready=0
  if [ "$ready" = "1" ]; then
    say "querying rank 0 on lefty; it forwards the request to rank 1"
    if [ -n "$workload" ]; then
      run_pair_bench "$client" "$workload" "$mode" || client_rc=$?
    else
      ssh -o ConnectTimeout=8 "$TS_L" "curl -s -m 2400 -X POST 'http://127.0.0.1:$HTTP0/v1/generate?ids=$IDS&nsteps=$NSTEPS${EXTRA_Q:+&$EXTRA_Q}' > /tmp/tp2_r0_resp.json; echo \"   rank0 rc=\$? resp=\$(head -c 100 /tmp/tp2_r0_resp.json)\""
    fi
  fi
  for RK in 0 1; do
    H="$TS_L"; RLOG="$RLOG0"
    if [ "$RK" = "1" ]; then H="$TS_R"; RLOG="$RLOG1"; fi
    ssh -o ConnectTimeout=8 "$H" "grep -E '^LOGITS |LOGITS_SUM|CHAIN_OK|CHAIN_FAIL|GREEDY_OK|GREEDY_FAIL|TP_RANK|TP_COMM|TP_PUSH' $RLOG > /tmp/tp2_r${RK}_logits.txt 2>/dev/null; echo \"   rank$RK logits lines: \$(wc -l < /tmp/tp2_r${RK}_logits.txt)\""
    scp -q "$H:/tmp/tp2_r${RK}_logits.txt" "$OUT/rank${RK}_logits.txt"
    scp -q "$H:$RLOG" "$OUT/rank$RK.log" || client_rc=1
    if [ "${PREFILL_TRACE:-0}" = 1 ]; then
      if ! grep -q "^PREFILL_TRACE_OK rank=$RK frames=$((NLAY + 1))$" "$OUT/rank$RK.log" ||
         ! scp -q "$H:/tmp/$RUN_OWNER.rank$RK.prefill" "$OUT/rank$RK.prefill"; then
        echo "   rank$RK: missing full prefill trace" >&2
        client_rc=1
      fi
    fi
    scp -q "$H:/tmp/$RUN_OWNER.rank$RK.chain" "$OUT/rank${RK}_chain.txt" 2>/dev/null || echo "   rank$RK: no chain file"
    echo "   rank$RK tail:"; ssh -o ConnectTimeout=8 "$H" "tail -3 $RLOG" | sed 's/^/      /'
  done
  # Require both ranks to finish, in addition to any client-side verification.
  local bad=$((1 - ready))
  if [ "$client_rc" != 0 ]; then bad=1; fi
  for RK in 0 1; do
    if ! grep -q "$finish" "$OUT/rank${RK}.log" 2>/dev/null; then bad=1; fi
    if [ "${P6_HOST_EMBED:-0}" = 1 ] && ! grep -q '^HOST_EMBED_OK$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing host embedding execution" >&2
      bad=1
    fi
    if [ "${P6_MOE_HC_DEVICE_PREP:-0}" = 1 ] && ! grep -q "^MOE_HC_PREP_OK$" "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing GPU MoE preparation" >&2
      bad=1
    fi
    if [ "${P6_DFFN_COMPACT_TILE:-0}" = 1 ] && ! grep -q "^DFFN_COMPACT_TILE_OK rows=64$" "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing compact EXL3 tile dispatch" >&2
      bad=1
    fi
    if [ "${P6_KDA_GRAPH:-0}" = 1 ] && ! grep -q "^KDA_GRAPH_REPLAY_OK$" "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing KDA recurrence graph replay" >&2
      bad=1
    fi
    if [ "${P6_KDA_HC_DEVICE_PREP:-0}" = 1 ] && ! grep -q "^KDA_HC_PREP_OK$" "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing device KDA input preparation" >&2
      bad=1
    fi
    if [ "${P6_ATTN_HC_APPLY_GPU:-0}" = 1 ] && ! grep -q "^ATTN_HC_APPLY_OK$" "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing device attention residual" >&2
      bad=1
    fi
    if [[ "$expect_warm_reuse" = 1 && "${P6_ATTN_HC_CACHE:-0}" = 1 ]] && ! grep -q "^ATTN_HC_CACHE_OK$" "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing attention hyperconnection cache reuse" >&2
      bad=1
    fi
    if [[ "$expect_warm_reuse" = 1 && "${P6_MOE_HC_CACHE:-0}" = 1 ]] && ! grep -q '^MOE_HC_CACHE_OK$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing MoE hyperconnection cache reuse" >&2
      bad=1
    fi
    if [[ "$expect_warm_reuse" = 1 && "${P6_MOE_RESIDENT_META:-0}" = 1 ]] && ! grep -q '^MOE_RESIDENT_META_OK$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing fully resident MoE metadata bypass" >&2
      bad=1
    fi
    if [ "${P6_GPU_SHARED:-0}" = 1 ] && ! grep -q '^GPU_SHARED_OK$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing GPU shared-expert execution" >&2
      bad=1
    fi
    if [ "${P6_KDA_PAIR_PROJ:-0}" = 1 ] && ! grep -q '^KDA_PAIR_PROJ_OK rows=2$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing two-row KDA input projection" >&2
      bad=1
    fi
    if [[ "${P6_KDA_PROJ_DEVICE:-0}" = 1 || "${P6_KDA_OUTPUT_DEVICE:-0}" = 1 || "${P6_KDA_GATE_DEVICE:-0}" = 1 || "${P6_KDA_DECAY_DEVICE:-0}" = 1 || "${P6_KDA_BETA_DEVICE:-0}" = 1 ]]; then
      local kda_rows="${DECODE_R:-1}"
      if [[ -n "$workload" && "$mode" = speculative ]]; then kda_rows='[12]'; fi
      if [ "${P6_KDA_BETA_DEVICE:-0}" = 1 ] && ! grep -Eq "^KDA_BETA_DEVICE_OK rows=$kda_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device KDA beta for the requested decode shape" >&2
        bad=1
      fi
      if [ "${P6_KDA_DECAY_DEVICE:-0}" = 1 ] && ! grep -Eq "^KDA_DECAY_DEVICE_OK rows=$kda_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device KDA decay for the requested decode shape" >&2
        bad=1
      fi
      if [ "${P6_KDA_GATE_DEVICE:-0}" = 1 ] && ! grep -Eq "^KDA_GATE_DEVICE_OK rows=$kda_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device KDA gate for the requested decode shape" >&2
        bad=1
      fi
      if [ "${P6_KDA_OUTPUT_DEVICE:-0}" = 1 ] && ! grep -Eq "^KDA_OUTPUT_DEVICE_OK rows=$kda_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device KDA output for the requested decode shape" >&2
        bad=1
      fi
      if ! grep -Eq "^KDA_PROJ_DEVICE_OK rows=$kda_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device KDA projection handoff for the requested decode shape" >&2
        bad=1
      fi
    fi
    if [ "${P6_DSA_PAIR_MLA:-0}" = 1 ] && ! grep -q '^DSA_PAIR_MLA_OK rows=2$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing two-row DSA attention dispatch" >&2
      bad=1
    fi
    if [[ "${P6_DSA_PROJ_BUNDLE:-0}" = 1 || "${P6_DSA_OUTPUT_DEVICE:-0}" = 1 ]]; then
      local dsa_rows="${DECODE_R:-1}"
      if [[ -n "$workload" && "$mode" = speculative ]]; then dsa_rows='[12]'; fi
      if [ "${P6_DSA_OUTPUT_DEVICE:-0}" = 1 ] && ! grep -Eq "^DSA_OUTPUT_DEVICE_OK rows=$dsa_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device DSA output projection for the requested decode shape" >&2
        bad=1
      fi
      if [ "${P6_DSA_PROJ_BUNDLE:-0}" = 1 ] && ! grep -Eq "^DSA_PROJ_BUNDLE_OK rows=$dsa_rows$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing DSA projection bundle for the requested decode shape" >&2
        bad=1
      fi
    fi
    if [[ "${P6_GPU_ROUTE_FFN:-0}" = 1 || "${P6_GPU_MOE_REUSE:-0}" = 1 || "${P6_GPU_MOE_HC:-0}" = 1 ]]; then
      local row_pattern="${DECODE_R:-1}"
      if [[ -n "$workload" && "$mode" = speculative ]]; then row_pattern='[12]'; fi
      if [ "${P6_GPU_MOE_HC:-0}" = 1 ] && ! grep -Eq "^GPU_MOE_HC_OK rows=$row_pattern$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing GPU MoE hyperconnection update for the requested decode shape" >&2
        bad=1
      fi
      if [ "${P6_GPU_MOE_REUSE:-0}" = 1 ] && ! grep -Eq "^GPU_MOE_REUSE_OK rows=$row_pattern$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing router activation reuse for the requested decode shape" >&2
        bad=1
      fi
      if ! grep -Eq "^DFFN_DEVICE_ROUTES_OK rows=$row_pattern$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing device route-to-FFN handoff for the requested decode shape" >&2
        bad=1
      fi
    fi
    if [ "${P6_GPU_ROUTE:-0}" = 1 ] && ! grep -q '^GPU_ROUTE_OK topk=8$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing GPU route execution" >&2
      bad=1
    fi
    if [ "${P6_TP_ASYNC:-0}" = 1 ] && ! grep -q "^SEC_TPRED .* stream=explicit " "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing explicit-stream routed reduction" >&2
      bad=1
    fi
    if [[ "$expect_warm_reuse" = 1 && "${P6_DFFN_TABLE_CACHE:-0}" = 1 ]] && ! grep -q '^DFFN_TABLE_CACHE_OK$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing resident FFN table reuse" >&2
      bad=1
    fi
    if [ "${P6_DFFN_GRAPH_ASYNC:-0}" = 1 ] && ! grep -q '^DFFN_GRAPH_ASYNC_OK$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: missing asynchronous FFN graph replay" >&2
      bad=1
    fi
    if [ "${P6_DFFN_GRAPH:-0}" = 1 ] && ! grep -q '^DFFN_GRAPH_READY nodes=15$' "$OUT/rank$RK.log"; then
      echo "   rank$RK: FFN graph was requested but never captured" >&2
      bad=1
    fi
    if [ "${P6_SLAB_DONTNEED:-0}" = 1 ] &&
       { ! grep -Eq '^VRAM_READ_HINT page_bytes=[1-9][0-9]*$' "$OUT/rank$RK.log" ||
         grep -q '^VRAM_READ_HINT_FAIL' "$OUT/rank$RK.log"; }; then
      echo "   rank$RK: eager slab page-cache hint did not run successfully" >&2
      bad=1
    fi
    if [ "$MEM_TRACE" = 1 ]; then
      grep '^GLM_MEMORY ' "$OUT/rank$RK.log" >"$OUT/rank$RK.memory" || bad=1
      if ! grep -Eq "^GLM_MEMORY rank=$RK phase=after_decode rss_kib=[1-9][0-9]* rss_peak_kib=[1-9][0-9]* cuda_used_bytes=[0-9]+ cuda_total_bytes=[1-9][0-9]* cuda_query_rc=0$" "$OUT/rank$RK.memory"; then
        echo "   rank$RK: missing final memory sample" >&2
        bad=1
      fi
    fi
    if [ "${GATE_FULL:-0}" = 1 ]; then
      H="$TS_L"
      if [ "$RK" = 1 ]; then H="$TS_R"; fi
      if [ "${GATE_ROLLBACK:-0}" = 1 ]; then
        if ! grep -q "^GLM_TARGET_ROLLBACK_OK rank=$RK rejected=1920 replayed=1919$" "$OUT/rank$RK.log"; then
          echo "   rank$RK: missing target rollback capture" >&2
          bad=1
        fi
      elif [ "${DECODE_R:-1}" = 2 ] && ! grep -q "^GLM_TARGET_BATCH_CHAIN_OK rank=$RK rows=2$" "$OUT/rank$RK.log"; then
        echo "   rank$RK: missing two-row target capture" >&2
        bad=1
      fi
      if ! grep -q "^GLM_GATE_CAPTURE_OK rank=$RK$" "$OUT/rank$RK.log" ||
         ! scp -q "$H:/tmp/$RUN_OWNER.rank$RK.numeric" "$OUT/rank$RK.numeric"; then
        bad=1
      fi
    fi
  done
  say "collected under $OUT"
  if [ "$bad" = "1" ]; then
    echo "   RUN FAILED: readiness, client, or rank verification failed (expected $finish)"
    grep -hE "GLM_GATE_FAIL|CHAIN_FAIL|GREEDY_FAIL|GPU_KDA_FAIL|KDA_PROJ_DEVICE_FAIL|KDA_OUTPUT_DEVICE_FAIL|GPU_DSA_MLA_FAIL|DSA_PROJ_BUNDLE_FAIL|DSA_OUTPUT_DEVICE_FAIL|GPU_ROUTE_FAIL|GPU_SHARED_FAIL|GPU_MOE_HC_FAIL|TP_PUSH_FAIL|TP_FAIL|TPRED_FAIL|EXL3FAIL|MMSYNC|FDEC_FAIL|Segmentation" "$OUT"/rank*.log 2>/dev/null | tail -3 | sed 's/^/      /'
    return 1
  fi
}

do_gate() {
  if [ ! -f "$OUT/single_logits.txt" ]; then
    echo "GATE: no baseline at $OUT/single_logits.txt -- run MODE=single first (same STAMP)"; exit 1
  fi
  say "gate: pair logits vs world=1 baseline (rel tol ${TOL:-1e-6})"
  python3 "$ROOT/scripts/tp_gate.py" "$OUT/single_logits.txt" "$OUT/rank0_logits.txt" "$OUT/rank1_logits.txt" --rel "${TOL:-1e-6}"
  say "chain digests (hashes: exact match not expected across a split, recorded for the record)"
  for f in single_chain rank0_chain rank1_chain; do
    [ -f "$OUT/$f.txt" ] && echo "   $f: $(grep -c '^phase1 layer' "$OUT/$f.txt") layers, md5 $(md5sum "$OUT/$f.txt" | cut -d' ' -f1)"
  done
}

if [[ "${GATE_ROLLBACK:-0}" = 1 && ( "${GATE_FULL:-0}" != 1 || "${DECODE_R:-1}" != 2 ) ]]; then
  echo "GATE_ROLLBACK requires GATE_FULL=1 and DECODE_R=2" >&2
  exit 2
fi

if [[ "${GATE_FULL:-0}" = 1 && "$MODE" != pair ]]; then
  echo "GATE_FULL requires pair mode" >&2
  exit 2
fi

if [[ "$MODE" != gate && ( -n "${TP_VYB_DIR:-}" || -n "${TP_VYB_SHA256:-}" ) ]]; then
  if [[ "${TP_VYB_DIR:-}" != /* || ! "${TP_VYB_SHA256:-}" =~ ^[a-f0-9]{64}$ ]]; then
    echo "TP_VYB_DIR must be absolute and TP_VYB_SHA256 must be a lowercase SHA-256" >&2
    exit 2
  fi
fi

case "$MODE" in
  single) do_single ;;
  pair)   do_pair ;;
  gate)   do_gate ;;
  *) echo "usage: $0 single|pair|gate [NLAY] [NSTEPS] [STAMP]"; exit 2 ;;
esac
