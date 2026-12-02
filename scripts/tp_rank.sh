#!/usr/bin/env bash
# tp_rank.sh -- start ONE glm_serve TP rank on the host it runs on.
# Launched by scripts/tp_pair.sh over ssh so no long compound ssh command is ever composed.
#
# env in:  RANK (0 default)  WORLD (1 default)  NLAY (45)  NSTEPS (1)
#          VYBFORGE_SERVE_PORT, VYBFORGE_TP_PORT, VYBFORGE_CHAIN_OUT (optional overrides)
#          SKIP_MTP defaults to 1 (the MTP DEQFAIL rc=700 path kills startup otherwise)
# Host-local resolution (the two Sparks do NOT share absolute paths):
#   * model: /mnt/apex/... on lefty, /srv/models/glm53-checkpoint on righty
#   * stdlib/bindings: lefty builds against ~/Projects/Vyb, righty against /tmp/nccltest
#   * binary: ~/Projects/Vyb/build2/vyb on lefty, /srv/models/vybforge/vyb on righty
set -u

RANK="${RANK:-0}"
WORLD="${WORLD:-1}"
NLAY="${NLAY:-45}"
PORT="${VYBFORGE_SERVE_PORT:-8091}"
TPPORT="${VYBFORGE_TP_PORT:-18460}"
CHAIN="${VYBFORGE_CHAIN_OUT:-/tmp/pair${RANK}_chain.txt}"
PEER="${VYBFORGE_TP_PEER:-192.168.192.1}"
# rank 0 is the ONLY endpoint; it pushes the request to rank 1 at this address:port (round 229).
# Set on rank 0 only -- rank 1 never pushes.
PUSH_PEER="${VYBFORGE_TP_HTTP_PEER:-}"
PUSH_PORT="${VYBFORGE_TP_HTTP_PORT:-}"

ENG=/srv/models/vybforge
cd "$ENG" || exit 1

# TP_VYB_DIR selects a Spark-native build with its matching stdlib and bindings.
if [[ -n "${TP_VYB_DIR:-}" || -n "${TP_VYB_SHA256:-}" ]]; then
  if [[ "${TP_VYB_DIR:-}" != /* || ! "${TP_VYB_SHA256:-}" =~ ^[a-f0-9]{64}$ ]]; then
    echo "TP_FAIL invalid toolchain pin" >&2
    exit 1
  fi
  BIN="$TP_VYB_DIR/build/vyb"
  STD="$TP_VYB_DIR/stdlib"
  CUDA="$TP_VYB_DIR/bindings/cuda"
else
  if [ -x "$ENG/vyb" ]; then BIN="$ENG/vyb"; else BIN="$HOME/Projects/Vyb/build2/vyb"; fi
  if [ -d "$HOME/Projects/Vyb/stdlib/network" ]; then
    STD="$HOME/Projects/Vyb/stdlib"
    CUDA="$HOME/Projects/Vyb/bindings/cuda"
  else
    STD=/tmp/nccltest/stdlib
    CUDA=/tmp/nccltest/bindings/cuda
  fi
fi
NET="$STD/network"
if [[ ! -x "$BIN" || ! -d "$NET" || ! -d "$CUDA" ]]; then
  echo "TP_FAIL incomplete toolchain at $BIN (stdlib $STD, CUDA $CUDA)" >&2
  exit 1
fi
if ! bin_sum=$(sha256sum < "$BIN"); then
  echo "TP_FAIL cannot hash compiler $BIN" >&2
  exit 1
fi
bin_sha256=${bin_sum%% *}
if [[ -n "${TP_VYB_SHA256:-}" && "$bin_sha256" != "$TP_VYB_SHA256" ]]; then
  echo "TP_FAIL compiler SHA-256 mismatch at $BIN (got $bin_sha256)" >&2
  exit 1
fi
printf 'TP_TOOLCHAIN rank=%s sha256=%s bin=%q stdlib=%q cuda=%q\n' "$RANK" "$bin_sha256" "$BIN" "$STD" "$CUDA"
# Model dir: PREFER A LOCAL COPY ON BOTH NODES. lefty used to read /mnt/apex, which is apex's
# /usr/export over Wi-Fi NFS at a measured 38.9 MB/s (dd iflag=direct) against 2.8 GB/s for righty's
# local NVMe -- that asymmetry alone produced ~1 s/layer of all-reduce barrier idle and made every
# pair measurement meaningless. /mnt/apex stays only as a fallback.
if [ -n "${VYBFORGE_GX_DIR:-}" ]; then
  GX="$VYBFORGE_GX_DIR"
  if [ ! -r "$GX/model.safetensors.index.json" ]; then
    echo "TP_FAIL checkpoint index is unreadable in $GX" >&2
    exit 1
  fi
elif [ -d /srv/models/glm53-checkpoint ]; then
  GX=/srv/models/glm53-checkpoint
else
  GX=/mnt/apex/rick/vybforge/glm53-checkpoint
fi

printf 'TP_CHECKPOINT rank=%s dir=%s\n' "$RANK" "$GX"
rm -f "$CHAIN"

# THE COMMENTS MUST STAY OUT OF THE CONTINUATION. A `#` line inside a backslash-continued
# `env A=1 \` list TERMINATES the command: `env` runs with only the vars above it (that is the
# bare environment dump that appeared at the top of every rank log), and every assignment after
# the comment becomes an unexported shell variable, so the engine never sees it. Silently
# dropped: VYBFORGE_SKIP_MTP (rank dies in the MTP DEQFAIL rc=700 path), VYBFORGE_VRAM_GB (no
# residency), P6_FUSED_GATE (2nd computation of every projection), NCCL_IB_HCA and
# NCCL_SOCKET_IFNAME (the pair can pick different interfaces and never meet). Found by
# `bash -x scripts/tp_rank.sh`: the trace showed `+ env ... P6_ECACHE_GB=0`, then
# `+ VYBFORGE_VRAM_GB=0`, then the binary as a SEPARATE command.
#
# Env notes, kept above the command on purpose:
#   P6_FUSED_GATE defaults to 1 in the engine, which computes EVERY expert projection a second
#   time (the dequant reference) and prints FGATE lines -- per expert, per layer, per token. It
#   is a verification mode, not a serving mode.
#   VYBFORGE_SKIP_MTP must be 1 or startup dies in the known MTP stage rc=700 path.
#   VYBFORGE_VRAM_GB > 0 keeps this rank's owned expert trellises in a device slab.
#   The effective values are echoed below so a future truncation of this list is visible.
echo "TP_RANK_ENV rank=$RANK world=$WORLD nlay=$NLAY skip_mtp=${VYBFORGE_SKIP_MTP:-${SKIP_MTP:-1}} vram_gb=${VYBFORGE_VRAM_GB:-0} vram_od=${VYBFORGE_VRAM_OD:-0} vram_copy=${VYBFORGE_VRAM_COPY:-0} rfskip=${VYBFORGE_RFSKIP:-1} ukmcache=${VYBFORGE_UKMCACHE:-1} hcache_gb=${P6_HCACHE_GB:-1} idx_refresh=${VYBFORGE_IDX_REFRESH:-1} lgcache=${VYBFORGE_LGCACHE:-1} owner=${VYBFORGE_OWNER_FILE:-none} asplit=${VYBFORGE_ATTN_SPLIT:-0} shsplit=${VYBFORGE_SH_SPLIT:-0} rtdg=${VYBFORGE_RTDG:-0} dsync=${VYBFORGE_DSYNC:-0} decr=${VYBFORGE_DECODE_R:-1} fused_gate=${P6_FUSED_GATE:-0} nosync=${P6_FPROJ_NOSYNC:-0} bf16=${P6_BF16_ATTN:-1} bfgb=${P6_BFCACHE_GB:-12} ep_contig=${EP_CONTIG:-0} ecache_gb=${P6_ECACHE_GB:-0} nccl_if=${NCCL_SOCKET_IFNAME:-unset} bfchk=${VYBFORGE_BF16_CHECK:-0} deqns=${VYBFORGE_DEQ_NOSYNC:-0} dqres=${VYBFORGE_DEQ_RES:-1} digest=${VYBFORGE_DIGEST:-1} shbf=${VYBFORGE_SHBF16:-1} mmbf=${VYBFORGE_MMBF16:-0} fnbf=${VYBFORGE_FNBF16:-0} ffnsync=${P6_FFNSYNC:-0} moedet=${P6_MOEDET:-0} fuseddec=${P6_FUSED_DEC:-1} moebatch=${P6_MOE_BATCH:-0} htpin=${P6_HTPIN:-0} evt=${P6_EVT:-0} devrms=${P6_DEVRMS:-0}"

# EVERY comment about the launch env lives HERE, above the command, and NOTHING comments the
# continuation below. A `#` word inside the backslash-continued `env A=1 \` list terminates the
# command: `env` then runs with only the assignments above it (printing the bare environment) and
# every assignment after the comment becomes part of the NEXT command word-list. That is how
# VYBFORGE_SKIP_MTP / VYBFORGE_VRAM_GB / P6_FUSED_GATE / both NCCL pins were silently dropped, and
# it is live again in this file's history -- verify with `bash -x scripts/tp_rank.sh` after ANY edit.
#
#   P6_BF16_ATTN: BF16-RESIDENT ATTENTION IS DEFAULT ON. Validated at both shapes, gated both times:
#     single NLAY=6  worst 4.26e-05, step 2973 -> 2028 ms
#     pair   NLAY=6  worst 4.26e-05, rank0 == rank1, step 2985 -> 2029 ms
#     pair   NLAY=45 worst 4.43e-14 vs single (90/90 rows within 1e-6), step 43.1 s vs a 77-82 s
#   The budget sizes the resident q/k/v/o set + the four small KDA GEMM inputs: 34 KDA layers x
#   4 projections x 64 MB = 8.7 GB plus ~0.2 GB, so 12 GB covers every KDA layer with headroom.
#   Set P6_BF16_ATTN=0 to get the f64 dequant path back.
#   VYBFORGE_BF16_CHECK=1 is the ref-vs-A-vs-B mode for f_a/g_a/f_b/g_b (verification only).
# An empty environment value still enables these runtime probes.
[[ -n "${VYB_STR_STATS:-}" ]] || unset VYB_STR_STATS
[[ -n "${VYB_STR_DUMP:-}" ]] || unset VYB_STR_DUMP
exec env \
  VYB_STDLIB="$STD" \
  VYBFORGE_GX_DIR="$GX" \
  VYBFORGE_SKIP_MTP="${VYBFORGE_SKIP_MTP:-${SKIP_MTP:-1}}" \
  P6_DEVRMS="${P6_DEVRMS:-0}" \
  VYBFORGE_RANK="$RANK" \
  VYBFORGE_WORLD="$WORLD" \
  VYBFORGE_TP_PORT="$TPPORT" \
  VYBFORGE_TP_PEER="$PEER" \
  VYBFORGE_TP_HTTP_PEER="$PUSH_PEER" \
  VYBFORGE_TP_HTTP_PORT="$PUSH_PORT" \
  VYBFORGE_SERVE=1 \
  VYBFORGE_SERVE_PORT="$PORT" \
  VYBFORGE_NLAYERS="$NLAY" \
  VYBFORGE_GATE_OUT="${VYBFORGE_GATE_OUT:-}" \
  VYBFORGE_CHAIN_OUT="$CHAIN" \
  VYBFORGE_EP_CONTIG="${EP_CONTIG:-${VYBFORGE_EP_CONTIG:-0}}" \
  P6_LOGITS="${P6_LOGITS:-1}" \
  P6_ECACHE_GB="${P6_ECACHE_GB:-0}" \
  P6_FUSED_GATE="${P6_FUSED_GATE:-0}" \
  P6_FPROJ_NOSYNC="${P6_FPROJ_NOSYNC:-1}" \
  P6_BF16_ATTN="${P6_BF16_ATTN:-1}" \
  VYBFORGE_DEQ_NOSYNC="${VYBFORGE_DEQ_NOSYNC:-0}" \
  VYBFORGE_DEQ_RES="${VYBFORGE_DEQ_RES:-1}" \
  VYBFORGE_DIGEST="${VYBFORGE_DIGEST:-1}" \
  VYBFORGE_SHBF16="${VYBFORGE_SHBF16:-1}" \
  VYBFORGE_MMBF16="${VYBFORGE_MMBF16:-0}" \
  VYBFORGE_FNBF16="${VYBFORGE_FNBF16:-0}" \
  P6_FFNSYNC="${P6_FFNSYNC:-0}" \
  P6_FUSED_DEC="${P6_FUSED_DEC:-1}" \
  P6_GPU_DSA_MLA="${P6_GPU_DSA_MLA:-0}" \
  P6_GPU_KDA="${P6_GPU_KDA:-0}" \
  P6_GPU_TARGET_HEAD="${P6_GPU_TARGET_HEAD:-0}" \
  P6_DFFN_GRAPH="${P6_DFFN_GRAPH:-0}" \
  P6_GPU_SHARED="${P6_GPU_SHARED:-0}" \
  P6_GPU_ROUTE_FFN="${P6_GPU_ROUTE_FFN:-0}" \
  P6_GPU_ROUTE="${P6_GPU_ROUTE:-0}" \
  P6_TP_ASYNC="${P6_TP_ASYNC:-0}" \
  P6_DEVFFN_LAYER="${P6_DEVFFN_LAYER:-}" \
  P6_MOE_BATCH="${P6_MOE_BATCH:-0}" \
  P6_HTPIN="${P6_HTPIN:-0}" \
  P6_EVT="${P6_EVT:-0}" \
  P6_MOEDET="${P6_MOEDET:-0}" \
  P6_BFCACHE_GB="${P6_BFCACHE_GB:-12}" \
  VYBFORGE_BF16_CHECK="${VYBFORGE_BF16_CHECK:-0}" \
  VYBFORGE_VRAM_GB="${VYBFORGE_VRAM_GB:-0}" \
  VYBFORGE_VRAM_OD="${VYBFORGE_VRAM_OD:-0}" \
  VYBFORGE_VRAM_COPY="${VYBFORGE_VRAM_COPY:-0}" \
  VYBFORGE_RFSKIP="${VYBFORGE_RFSKIP:-1}" \
  VYBFORGE_UKMCACHE="${VYBFORGE_UKMCACHE:-1}" \
  VYBFORGE_IDX_REFRESH="${VYBFORGE_IDX_REFRESH:-1}" \
  VYBFORGE_LGCACHE="${VYBFORGE_LGCACHE:-1}" \
  VYBFORGE_OWNER_FILE="${VYBFORGE_OWNER_FILE:-}" \
  VYBFORGE_ATTN_SPLIT="${VYBFORGE_ATTN_SPLIT:-0}" \
  VYBFORGE_SH_SPLIT="${VYBFORGE_SH_SPLIT:-0}" \
  VYBFORGE_RTDG="${VYBFORGE_RTDG:-0}" \
  VYBFORGE_DSYNC="${VYBFORGE_DSYNC:-0}" \
  VYBFORGE_DECODE_R="${VYBFORGE_DECODE_R:-1}" \
  VYB_POOL_CAP_MB="${VYB_POOL_CAP_MB:-}" \
  VYBFORGE_RSSPH="${VYBFORGE_RSSPH:-0}" \
  VYBFORGE_SLICE="${VYBFORGE_SLICE:-0}" \
  VYB_ALLOC_TRACE="${VYB_ALLOC_TRACE:-}" \
  VYB_NORECLAIM="${VYB_NORECLAIM:-}" \
  MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-}" \
  MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-}" \
  P6_HCACHE_GB="${P6_HCACHE_GB:-1}" \
  NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 \
  NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  "$BIN" \
    --module-path native/glm53 --module-path native/tensor --module-path native/json \
    --module-path native/kernels --module-path native/torchload \
    --module-path "$NET" --module-path "$CUDA" \
    native/host/glm_serve.vyb
