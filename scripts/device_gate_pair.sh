#!/usr/bin/env bash
# Capture the frozen 45-layer numerical fixture on the resident execution path.
set -euo pipefail

if [[ $# != 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_NAME ARTIFACT_DIRECTORY\n' "$0" >&2
    exit 2
fi

run=$1
artifacts=$(realpath -m "$2")
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
mkdir -p "$(dirname "$artifacts")"
mkdir "$artifacts"
git rev-parse HEAD >"$artifacts/commit"
git status --short >"$artifacts/source-status"

layout=${VYBFORGE_DEVICE_BF16_LAYOUT:-checkpoint}
case "$layout" in checkpoint|coalesced) ;; *) printf 'Invalid BF16 layout: %s\n' "$layout" >&2; exit 2 ;; esac

route_traffic=${VYBFORGE_DEVICE_ROUTE_TRAFFIC:-0}
hc_balance=${VYBFORGE_DEVICE_HC_BALANCE:-serial}
hc_prefetch=${VYBFORGE_DEVICE_HC_PREFETCH:-0}
hc_defer_norm=${VYBFORGE_DEVICE_HC_DEFER_NORM:-0}
hc_shared_norm=${VYBFORGE_DEVICE_HC_SHARED_NORM:-0}
hc_pair_norm=${VYBFORGE_DEVICE_HC_PAIR_NORM:-0}
dense_shards=${VYBFORGE_DEVICE_DENSE_SHARDS:-0}
case "$dense_shards" in 0|1) ;; *) exit 2 ;; esac
hc_pair=${VYBFORGE_DEVICE_HC_PAIR:-0}
case "$hc_pair:$hc_shared_norm" in
    0:*|1:0) ;;
    *) exit 2 ;;
esac
case "$hc_shared_norm" in 0|1) ;; *) exit 2 ;; esac
hc_columns=${VYBFORGE_DEVICE_HC_COLUMNS:-0}
case "$hc_columns:$hc_pair:$hc_shared_norm" in 0:*|1:0:0) ;; *) exit 2 ;; esac
case "$hc_pair_norm:$hc_columns:$hc_pair:$hc_shared_norm" in
    0:*|1:0:0:0) ;;
    *) exit 2 ;;
esac
case "$route_traffic:$hc_balance" in
    0:serial|0:parallel|1:serial|1:parallel|0:warp|1:warp) ;;
    *) printf "Invalid diagnostics or hyperconnection mode\n" >&2; exit 2 ;;
esac

kda_layout=${VYBFORGE_DEVICE_KDA_LAYOUT:-replicated}
case "$kda_layout" in
    replicated) ;;
    head-sharded) [[ $layout == coalesced ]] || exit 2 ;;
    *) exit 2 ;;
esac
ffn_k4=${VYBFORGE_DEVICE_FFN_K4:-0}
shared_packed=${VYBFORGE_DEVICE_SHARED_PACKED:-0}
case "$shared_packed:$ffn_k4" in 0:*|1:1) ;; *) exit 2 ;; esac
attn_k4=${VYBFORGE_DEVICE_ATTN_K4:-0}
k4_columns=${VYBFORGE_DEVICE_K4_COLUMNS:-0}
target_k8=${VYBFORGE_DEVICE_TARGET_K8:-0}
case "$k4_columns:$ffn_k4:$attn_k4" in 0:*|1:1:*|1:0:1) ;; *) exit 2 ;; esac
case "$ffn_k4:$attn_k4" in
    0:0|0:1|1:0|1:1) ;;
    *) exit 2 ;;
esac
kda_rotate=${VYBFORGE_DEVICE_KDA_ROTATE:-0}
kda_batch_state=${VYBFORGE_DEVICE_KDA_BATCH_STATE:-0}
kda_compact=${VYBFORGE_DEVICE_KDA_COMPACT:-0}
case "$kda_compact:$kda_rotate" in 0:*|1:1) ;; *) exit 2 ;; esac
case "$kda_batch_state:$kda_rotate" in 0:*|1:1) ;; *) exit 2 ;; esac
kda_recompute=${VYBFORGE_DEVICE_KDA_RECOMPUTE:-0}
case "$kda_recompute:$kda_rotate" in
    0:*|1:1) ;;
    *) exit 2 ;;
esac
kda_packed=${VYBFORGE_DEVICE_KDA_PACKED:-0}
kda_packed_pairs=${VYBFORGE_DEVICE_KDA_PACKED_PAIRS:-0}
case "$kda_packed_pairs:$kda_packed" in 0:*|1:1) ;; *) exit 2 ;; esac
kda_pack_out=${VYBFORGE_DEVICE_KDA_PACK_OUT:-0}
kda_overlap=${VYBFORGE_DEVICE_KDA_OVERLAP:-0}
case "$kda_overlap" in 0|1) ;; *) exit 2 ;; esac
case "$kda_rotate" in 0|1) ;; *) exit 2 ;; esac
kda_beta_stage=${VYBFORGE_DEVICE_KDA_BETA_STAGE:-0}
case "$kda_beta_stage" in 0|1|products) ;; *) exit 2 ;; esac
router_stage=${VYBFORGE_DEVICE_ROUTER_STAGE:-0}
router_products=${VYBFORGE_DEVICE_ROUTER_PRODUCTS:-0}
route_prefix=${VYBFORGE_DEVICE_ROUTE_PREFIX:-0}
case "$route_prefix" in 0|1) ;; *) exit 2 ;; esac
case "$router_products" in 0|1) ;; *) exit 2 ;; esac
router_warps=${VYBFORGE_DEVICE_ROUTER_WARPS:-0}
case "$router_stage:$router_warps" in 0:0|0:1|1:0|1:1) ;; *) exit 2 ;; esac
shared_overlap=${VYBFORGE_DEVICE_SHARED_OVERLAP:-0}
shared_shards=${VYBFORGE_DEVICE_SHARED_SHARDS:-0}
ffn_split_exchange=${VYBFORGE_DEVICE_FFN_SPLIT_EXCHANGE:-0}
case "$ffn_split_exchange:$shared_shards:$shared_overlap" in
    0:*|1:1:1) ;;
    *) exit 2 ;;
esac
case "$shared_overlap" in 0|1) ;; *) exit 2 ;; esac
attn_prefetch=${VYBFORGE_DEVICE_ATTN_PREFETCH:-0}
case "$attn_prefetch" in
    0) ;;
    1) [[ $shared_overlap == 1 ]] || exit 2 ;;
    *) exit 2 ;;
esac
fast_plan=${VYBFORGE_DEVICE_FAST_PLAN:-0}
stack_replay=${VYBFORGE_DEVICE_STACK_REPLAY:-0}
case "$stack_replay" in 0|1) ;; *) exit 2 ;; esac
case "$fast_plan" in 0|1) ;; *) exit 2 ;; esac
load_pipeline=${VYBFORGE_DEVICE_LOAD_PIPELINE:-0}
load_order=${VYBFORGE_DEVICE_LOAD_ORDER:-expert}
case "$load_order:$load_pipeline" in expert:*|physical:1) ;; *) exit 2 ;; esac
case "$load_pipeline" in 0|1) ;; *) exit 2 ;; esac
dsa_layout=${VYBFORGE_DEVICE_DSA_LAYOUT:-replicated}
dsa_overlap=${VYBFORGE_DEVICE_DSA_OVERLAP:-0}
dsa_batch=${VYBFORGE_DEVICE_DSA_BATCH:-0}
dsa_donate=${VYBFORGE_DEVICE_DSA_DONATE:-0}
dfly_path=${VYBFORGE_DFLY2_GGUF:-}
if [[ -n $dfly_path && $dfly_path != /tmp/vybforge-dfly2-07c46b4b/model.gguf ]]; then
    printf 'Unexpected DFly2 checkpoint path\n' >&2
    exit 2
fi
case "$dsa_donate" in 0|1) ;; *) exit 2 ;; esac
dsa_panel=${VYBFORGE_DEVICE_DSA_PANEL:-0}
case "$dsa_panel:$dsa_batch" in 0:[01]|1:1) ;; *) exit 2 ;; esac
case "$dsa_overlap" in 0|1) ;; *) exit 2 ;; esac
case "$dsa_layout" in
    replicated) ;;
    head-sharded) [[ $layout == coalesced ]] || exit 2 ;;
    *) exit 2 ;;
esac

printf "%s\n" "$kda_layout" >"$artifacts/kda-layout"
printf "%s\n" "$dsa_layout" >"$artifacts/dsa-layout"
printf "%s\n" "$dsa_overlap" >"$artifacts/dsa-overlap"
printf "%s\n" "$dsa_batch" >"$artifacts/dsa-batch"
printf "%s\n" "$dsa_panel" >"$artifacts/dsa-panel"
printf "%s\n" "$load_pipeline" >"$artifacts/load-pipeline"
printf "%s\n" "$load_order" >"$artifacts/load-order"
printf "%s\n" "$fast_plan" >"$artifacts/fast-plan"
printf "%s\n" "$stack_replay" >"$artifacts/stack-replay"
printf "%s\n" "$shared_overlap" >"$artifacts/shared-overlap"
printf '%s\n' "$attn_prefetch" >"$artifacts/attn-prefetch"
printf "%s\n" "$shared_shards" >"$artifacts/shared-shards"
printf "%s\n" "$ffn_split_exchange" >"$artifacts/ffn-split-exchange"
printf "%s\n" "$shared_packed" >"$artifacts/shared-packed"
printf "%s:%s\n" "$router_stage" "$router_warps" >"$artifacts/router-mode"
printf "%s\n" "$router_products" >"$artifacts/router-products"
printf "%s\n" "$route_prefix" >"$artifacts/route-prefix"
printf "%s\n" "$kda_beta_stage" >"$artifacts/kda-beta-stage"
printf "%s\n" "$ffn_k4" >"$artifacts/ffn-k4"
printf "%s\n" "$attn_k4" >"$artifacts/attn-k4"
printf "%s\n" "$k4_columns" >"$artifacts/k4-columns"
printf "%s\n" "$target_k8" >"$artifacts/target-k8"
printf "%s\n" "$hc_pair" >"$artifacts/hc-pair"
printf '%s\n' "$hc_columns" >"$artifacts/hc-columns"
printf "%s\n" "$dense_shards" >"$artifacts/dense-shards"
printf "%s\n" "$kda_rotate" >"$artifacts/kda-rotate"
printf "%s\n" "$kda_batch_state" >"$artifacts/kda-batch-state"
printf "%s\n" "$kda_compact" >"$artifacts/kda-compact"
printf "%s\n" "$kda_recompute" >"$artifacts/kda-recompute"
printf "%s\n" "$kda_packed" >"$artifacts/kda-packed"
printf "%s\n" "$kda_packed_pairs" >"$artifacts/kda-packed-pairs"
printf "%s\n" "$kda_pack_out" >"$artifacts/kda-pack-out"
printf "%s\n" "$kda_overlap" >"$artifacts/kda-overlap"

exl3_warp_hadamard=${VYBFORGE_DEVICE_EXL3_WARP_HADAMARD:-0}
case "$exl3_warp_hadamard" in 0|1) ;; *) exit 2 ;; esac
exl3_stage=${VYBFORGE_DEVICE_EXL3_STAGE:-default}
exl3_prefetch=${VYBFORGE_DEVICE_EXL3_PREFETCH:-0}
exl3_warp_load=${VYBFORGE_DEVICE_EXL3_WARP_LOAD:-0}
exl3_singleton=${VYBFORGE_DEVICE_EXL3_SINGLETON:-0}
case "$exl3_prefetch:$exl3_warp_load:$exl3_stage" in
    0:0:*|1:0:paired-fused-reduce|0:1:paired-fused-reduce|0:2:paired-fused-reduce) ;;
    *) exit 2 ;;
esac
case "$exl3_stage" in default|dedicated|paired-fixed|paired-trellis|paired-fused|paired-fused-wide|paired-fused-reduce) ;; *) printf 'Invalid routed EXL3 stage: %s\n' "$exl3_stage" >&2; exit 2 ;; esac
printf "%s\n" "$exl3_prefetch" >"$artifacts/exl3-prefetch"
printf "%s\n" "$exl3_warp_load" >"$artifacts/exl3-warp-load"
rows=${VYBFORGE_DEVICE_GATE_ROWS:-1}
case "$rows" in
    1) test_source=native/host/test_glm_device_gate.vyb ;;
    2|4|6|8|16) test_source=native/host/test_glm_device_batch_gate.vyb ;;
    *) printf 'Invalid gate width: %s\n' "$rows" >&2; exit 2 ;;
esac
printf '%s\n' "$rows" >"$artifacts/rows"
rollback=${VYBFORGE_DEVICE_GATE_ROLLBACK:-0}
case "$rollback" in
    0) ;;
    1) [[ $rows != 1 ]] || { printf 'Rollback requires a batched target\n' >&2; exit 2; } ;;
    *) printf 'Invalid rollback selection: %s\n' "$rollback" >&2; exit 2 ;;
esac
printf '%s\n' "$rollback" >"$artifacts/rollback"
mixed=${VYBFORGE_DEVICE_GATE_MIXED:-0}
case "$mixed" in
    0) ;;
    1) [[ ( $rows == 4 || $rows == 8 || $rows == 16 ) && $rollback == 1 && $kda_rotate == 1 ]] || exit 2 ;;
    *) exit 2 ;;
esac
printf '%s\n' "$mixed" >"$artifacts/mixed"
tree=${VYBFORGE_DEVICE_GATE_TREE:-0}
draft_taps=${VYBFORGE_DEVICE_GATE_DRAFT_TAPS:-0}
case "$draft_taps" in 0|1) ;; *) exit 2 ;; esac
case "$tree" in
    0) ;;
    1) [[ $rows == 4 && $rollback == 1 && $kda_rotate == 1 && $mixed == 0 && $stack_replay == 0 ]] || exit 2 ;;
    *) exit 2 ;;
esac
if [[ $dsa_donate == 1 && ( $tree == 1 || $rows == 1 ) ]]; then exit 2; fi
if [[ -n $dfly_path && ( ( $rows != 4 && $rows != 6 ) || $dsa_donate != 1 || $mixed == 1 ) ]]; then exit 2; fi
printf '%s\n' "$dsa_donate" >"$artifacts/dsa-donate"
printf '%s\n' "$tree" >"$artifacts/tree"
stage="/tmp/vybforge-device-gate-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
toolchain_hash=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
peer=${TP_LEFTY_PEER_IP:-192.168.192.1}
port=${TP_DEVICE_PORT:-18446}
ptx=(native/build/{kda_decode,glm_kda_batch,dsa_mla,bfgemm,glm_bf16_row,layer,glm_shared_ffn,glm_route_select,exl3,exl3mv,glm_exl3_stage,glm_exl3_stage_pair,glm_exl3_stage_trellis,glm_exl3_stage_fused,glm_exl3_stage_fused_wide,glm_exl3_stage_fused_reduce,glm_exl3_stage_fused_reduce2,glm_exl3_stage_fused_reduce16,lm_head}.ptx)
if [[ $attn_prefetch == 1 ]]; then ptx+=(native/build/glm_attention_prefetch.ptx); fi
if [[ -n $dfly_path ]]; then ptx+=(native/build/{glm_dfly2_attention,glm_dfly2_moe,glm_dfly2_hc,glm_dfly2_correction}.ptx); fi
sm121=${VYBFORGE_DEVICE_SM121:-0}
case "$sm121" in 0|1) ;; *) exit 2 ;; esac
printf '%s\n' "$sm121" >"$artifacts/sm121"
bundle=$(mktemp "/tmp/vybforge-device-gate-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/gguf/gguf_index.vyb native/host/dfly2_live_gate.vyb "$test_source" native/exl3/map.bin "${ptx[@]}"
sha256sum "$bundle" "${ptx[@]}" >"$artifacts/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w "${TP_DEVICE_LOCK_WAIT:-3600}" 8
for node in "${nodes[@]}"; do
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    if [[ ${actual%% *} != "$toolchain_hash" ]]; then
        printf 'Compiler digest mismatch on %s\n' "$node" >&2
        exit 3
    fi
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
    if [[ -n $dfly_path ]]; then
        sha=996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673
        ssh -x "$node" "printf '%s  %s\n' $sha $dfly_path | sha256sum --check" >"$artifacts/$node.dfly2.sha256"
    fi
    if [[ $sm121 == 1 ]]; then
        ssh -o ConnectTimeout=5 "$node" "cd $stage && bash -s" <scripts/device_assemble_sm121.sh \
            >"$artifacts/$node.sm121.sha256"
    fi
done

if [[ $sm121 == 1 ]]; then cmp "$artifacts/${nodes[0]}.sm121.sha256" "$artifacts/${nodes[1]}.sm121.sha256"; fi

gate_env=(
    "VYB_STDLIB=$toolchain/stdlib"
    "VYBFORGE_DEVICE_SM121=$sm121"
    "VYBFORGE_DEVICE_BF16_LAYOUT=$layout"
    "VYBFORGE_DEVICE_KDA_LAYOUT=$kda_layout"
    "VYBFORGE_DEVICE_DSA_LAYOUT=$dsa_layout"
    "VYBFORGE_DEVICE_DSA_OVERLAP=$dsa_overlap"
    "VYBFORGE_DEVICE_DSA_BATCH=$dsa_batch"
    "VYBFORGE_DEVICE_DSA_DONATE=$dsa_donate"
    "VYBFORGE_DFLY2_GGUF=$dfly_path"
    "VYBFORGE_DEVICE_DSA_PANEL=$dsa_panel"
    "VYBFORGE_DEVICE_LOAD_PIPELINE=$load_pipeline"
    "VYBFORGE_DEVICE_LOAD_ORDER=$load_order"
    "VYBFORGE_DEVICE_FAST_PLAN=$fast_plan"
    "VYBFORGE_DEVICE_STACK_REPLAY=$stack_replay"
    "VYBFORGE_DEVICE_SHARED_OVERLAP=$shared_overlap"
    "VYBFORGE_DEVICE_ATTN_PREFETCH=$attn_prefetch"
    "VYBFORGE_DEVICE_SHARED_SHARDS=$shared_shards"
    "VYBFORGE_DEVICE_FFN_SPLIT_EXCHANGE=$ffn_split_exchange"
    "VYBFORGE_DEVICE_ROUTER_STAGE=$router_stage"
    "VYBFORGE_DEVICE_ROUTER_INTERVAL=${VYBFORGE_DEVICE_ROUTER_INTERVAL:-0}"
    "VYBFORGE_DEVICE_ROUTE_GROUP_PARALLEL=${VYBFORGE_DEVICE_ROUTE_GROUP_PARALLEL:-0}"
    "VYBFORGE_DEVICE_ROUTER_PRODUCTS=$router_products"
    "VYBFORGE_DEVICE_ROUTE_PREFIX=$route_prefix"
    "VYBFORGE_DEVICE_ROUTER_WARPS=$router_warps"
    "VYBFORGE_DEVICE_KDA_BETA_STAGE=$kda_beta_stage"
    "VYBFORGE_DEVICE_FFN_K4=$ffn_k4"
    "VYBFORGE_DEVICE_SHARED_PACKED=$shared_packed"
    "VYBFORGE_DEVICE_ATTN_K4=$attn_k4"
    "VYBFORGE_DEVICE_K4_COLUMNS=$k4_columns"
    "VYBFORGE_DEVICE_TARGET_K8=$target_k8"
    "VYBFORGE_DEVICE_KDA_ROTATE=$kda_rotate"
    "VYBFORGE_DEVICE_KDA_BATCH_STATE=$kda_batch_state"
    "VYBFORGE_DEVICE_KDA_PHASED=${VYBFORGE_DEVICE_KDA_PHASED:-0}"
    "VYBFORGE_DEVICE_KDA_PREPARE_BATCH=${VYBFORGE_DEVICE_KDA_PREPARE_BATCH:-0}"
    "VYBFORGE_DEVICE_KDA_COMPACT=$kda_compact"
    "VYBFORGE_DEVICE_KDA_RECOMPUTE=$kda_recompute"
    "VYBFORGE_DEVICE_KDA_PACKED=$kda_packed"
    "VYBFORGE_DEVICE_KDA_PACKED_PAIRS=$kda_packed_pairs"
    "VYBFORGE_DEVICE_KDA_PACK_OUT=$kda_pack_out"
    "VYBFORGE_DEVICE_KDA_OVERLAP=$kda_overlap"
    "VYBFORGE_DEVICE_EXL3_STAGE=$exl3_stage"
    "VYBFORGE_DEVICE_EXL3_PREFETCH=$exl3_prefetch"
    "VYBFORGE_DEVICE_EXL3_WARP_LOAD=$exl3_warp_load"
    "VYBFORGE_DEVICE_EXL3_SINGLETON=$exl3_singleton"
    "VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=$exl3_warp_hadamard"
    "VYBFORGE_DEVICE_ROUTE_TRAFFIC=$route_traffic"
    "VYBFORGE_DEVICE_HC_BALANCE=$hc_balance"
    "VYBFORGE_DEVICE_HC_PREFETCH=$hc_prefetch"
    "VYBFORGE_DEVICE_HC_DEFER_NORM=$hc_defer_norm"
    "VYBFORGE_DEVICE_HC_SHARED_NORM=$hc_shared_norm"
    "VYBFORGE_DEVICE_HC_PAIR_NORM=$hc_pair_norm"
    "VYBFORGE_DEVICE_HC_PAIR=$hc_pair"
    "VYBFORGE_DEVICE_HC_COLUMNS=$hc_columns"
    "VYBFORGE_DEVICE_DENSE_SHARDS=$dense_shards"
    "VYBFORGE_DEVICE_GATE_ROWS=$rows"
    "VYBFORGE_DEVICE_GATE_ROLLBACK=$rollback"
    "VYBFORGE_DEVICE_GATE_MIXED=$mixed"
    "VYBFORGE_DEVICE_GATE_TREE=$tree"
    "VYBFORGE_DEVICE_GATE_DRAFT_TAPS=$draft_taps"
    "PORT=$port"
    "PEER_IP=$peer"
    "NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0"
    "NCCL_SOCKET_IFNAME=enp1s0f0np0"
)
gate_program=(
    "$toolchain/build/vyb"
    --module-path native/glm53
    --module-path native/gguf
    --module-path native/tensor
    --module-path native/torchload
    --module-path native/json
    --module-path "$toolchain/stdlib/network"
    --module-path "$toolchain/bindings/cuda"
    "$test_source"
)

pids=()
printf -v remote_stage '%q' "$stage"
for rank in 0 1; do
    printf -v launch '%q ' timeout -k 30s 1800s env "${gate_env[@]}" \
        "VYBFORGE_DEVICE_GATE_CAPTURE=$stage/rank$rank.numeric" "RANK=$rank" "${gate_program[@]}"
    ssh -o ConnectTimeout=5 "${nodes[rank]}" "cd $remote_stage && $launch" \
        >"$artifacts/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 ]]; then sleep 4; fi
done

rc=0
for rank in 0 1; do
    if ! wait "${pids[rank]}"; then rc=1; fi
    if [[ $dsa_donate == 1 ]] &&
        ! grep -qx "GLM_DEVICE_DSA_DONATION_GATE_OK rank=$rank layers=35,39,43 committed=22" "$artifacts/rank$rank.log"; then rc=1; fi
    if ! grep -q "^GLM_DEVICE_GATE_CAPTURE_OK rank=$rank tensors=138$" "$artifacts/rank$rank.log"; then rc=1; fi
    if scp -q "${nodes[rank]}:$stage/rank$rank.numeric" "$artifacts/rank$rank.numeric.partial"; then
        mv -- "$artifacts/rank$rank.numeric.partial" "$artifacts/rank$rank.numeric" || rc=1
    else
        rc=1
    fi
done
if [[ -n $dfly_path && $rc == 0 ]]; then
    for rank in 0 1; do
        sed -n 's/^GLM_DFLY2_LIVE_BODY_OK .* digest=//p' "$artifacts/rank$rank.log" >"$artifacts/rank$rank.dfly2-digest"
        [[ -s $artifacts/rank$rank.dfly2-digest ]] || rc=1
        sed -n 's/^GLM_DFLY2_LIVE_DECODE_OK .* ids=//p' "$artifacts/rank$rank.log" >"$artifacts/rank$rank.dfly2-ids"
        [[ -s $artifacts/rank$rank.dfly2-ids ]] || rc=1
    done
    cmp "$artifacts/rank0.dfly2-digest" "$artifacts/rank1.dfly2-digest" || rc=1
    cmp "$artifacts/rank0.dfly2-ids" "$artifacts/rank1.dfly2-ids" || rc=1
fi
exit "$rc"
