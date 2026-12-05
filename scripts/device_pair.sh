#!/usr/bin/env bash
# Launch the native device generator on the paired Sparks from Godzilla.
set -euo pipefail

usage() { printf 'Usage: %s {code|math|code-context|math-context} TOKEN_LIMIT RUN_NAME\n' "$0" >&2; }
if [[ $# != 3 ]]; then usage; exit 2; fi
workload=$1
limit=$2
run=$3
case "$workload" in code|math|code-context|math-context) ;; *) usage; exit 2 ;; esac
if [[ ! $limit =~ ^[1-9][0-9]*$ || ! $run =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then usage; exit 2; fi

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
toolchain_hash=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
aot_runtime_sha=${VYBFORGE_DEVICE_AOT_RUNTIME_SHA:-}
if [[ -n $aot_runtime_sha ]]; then
    [[ $aot_runtime_sha =~ ^[0-9a-f]{64}$ && $toolchain =~ ^/tmp/vybforge-aot-runtime-[0-9a-f]{8,40}$ ]] || exit 2
fi
rank0=${TP_LEFTY:-lefty.tail62b3b3.ts.net}
rank1=${TP_RIGHTY:-righty.tail62b3b3.ts.net}
peer=${TP_LEFTY_PEER_IP:-192.168.192.1}
port=${TP_DEVICE_PORT:-18445}
http=${VYBFORGE_DEVICE_HTTP:-0}
trace=${VYBFORGE_DEVICE_NSYS:-0}
http_port=${VYBFORGE_DEVICE_HTTP_PORT:-18670}
peer_port=${VYBFORGE_DEVICE_PEER_PORT:-18671}
right_address=${VYBFORGE_DEVICE_RIGHT_ADDRESS:-192.168.192.2}
case "$http:$trace" in 0:0|0:1|1:0) ;; *) usage; exit 2 ;; esac
if [[ $trace == 1 && $limit -lt 5 ]]; then
    printf 'A warmed CUDA trace requires at least five generated tokens\n' >&2
    exit 2
fi
workloads=(code math code-context math-context)
request_budget=8
if [[ $http == 1 && $limit != 160 ]]; then
    printf 'Paired HTTP benchmark requires TOKEN_LIMIT=160\n' >&2
    exit 2
fi
layout=${VYBFORGE_DEVICE_BF16_LAYOUT:-checkpoint}
case "$layout" in checkpoint|coalesced) ;; *) printf 'Invalid BF16 layout: %s\n' "$layout" >&2; exit 2 ;; esac

spec_mode=${VYBFORGE_DEVICE_SPEC_MODE:-off}
case "$spec_mode" in
    off) ;;
    lookup|lookup-hybrid|lookup-sixteen|dfly2|dfly2-four|dspark|dspark-wide|mtp|mtp-four|mtp-wide|mtp-mixed|mtp-tree|dflash|dflash-two|dflash-six|dflash-wide|dflash-tree|dflash-adaptive|dflash-adaptive-wide|dflash-confidence)
        if [[ $layout != coalesced ]]; then
            printf 'Speculative verification requires coalesced BF16\n' >&2
            exit 2
        fi
        if [[ $trace == 1 && (($spec_mode != mtp* && $spec_mode != dflash* && $spec_mode != dspark* && $spec_mode != lookup-sixteen) || $limit -lt 32) ]]; then
            printf 'Speculative traces require a native draft mode and at least 32 output tokens\n' >&2
            exit 2
        fi
        ;;
    *) printf 'Invalid speculative mode: %s\n' "$spec_mode" >&2; exit 2 ;;
esac

mtp_gpu_verify=${VYBFORGE_DEVICE_MTP_VERIFY_GPU:-0}
case "$mtp_gpu_verify:$spec_mode" in 0:*|1:mtp*|1:dflash*|1:dfly2*|1:dspark*) ;; *) exit 2 ;; esac
mtp_probe=${VYBFORGE_DEVICE_MTP_PROBE:-0}
case "$mtp_probe:$spec_mode:$http" in
    0:*|1:mtp*:0) ;;
    *) printf 'Draft probe requires a native MTP CLI run\n' >&2; exit 2 ;;
esac
if [[ $spec_mode == *-tree && ($mtp_gpu_verify != 1 || $mtp_probe != 0 ||
    ${VYBFORGE_DEVICE_STACK_REPLAY:-0} != 0 || ${VYBFORGE_DEVICE_KDA_ROTATE:-0} != 1) ]]; then
    printf 'Tree verification requires GPU verification and rotating KDA state without replay or draft probing\n' >&2
    exit 2
fi
bench_mode=greedy
if [[ $spec_mode == mtp* || $spec_mode == dflash* || $spec_mode == dspark* || $spec_mode == dfly2* || $spec_mode == lookup-sixteen ]]; then
    bench_mode=speculative
fi
dflash_checkpoint=
dflash_sha=
dflash_selector=${VYBFORGE_DFLASH2_SELECTOR:-0}
dflash_mma=${VYBFORGE_DFLASH2_MMA:-0}
dflash_q4_mlp=${VYBFORGE_DFLASH2_Q4_MLP:-0}
dflash_q4_query_output=${VYBFORGE_DFLASH2_Q4_QUERY_OUTPUT:-0}
dflash_mlp_shards=${VYBFORGE_DFLASH2_MLP_SHARDS:-0}
dflash_k4=${VYBFORGE_DFLASH2_K4:-0}
dflash_margin_trace=${VYBFORGE_DFLASH2_MARGIN_TRACE:-0}
dflash_copy=${VYBFORGE_DFLASH2_COPY:-0}
case "$dflash_copy" in
    0) ;;
    1) [[ $spec_mode == dflash* ]] || exit 2 ;;
    *) exit 2 ;;
esac
case "$dflash_mma" in
    0) ;;
    1) [[ $spec_mode == dflash* ]] || exit 2 ;;
    *) exit 2 ;;
esac
case "$dflash_q4_mlp:$dflash_mma:$spec_mode" in
    0:*|1:0:dflash*|dot:0:dflash*) ;;
    *) exit 2 ;;
esac
case "$dflash_mlp_shards:$dflash_mma:$spec_mode" in
    0:*|1:0:dflash*|1:0:dspark*) ;;
    *) exit 2 ;;
esac
case "$dflash_k4:$dflash_mma:$spec_mode" in
    0:*|1:0:dflash*) ;;
    *) exit 2 ;;
esac
case "$dflash_margin_trace:$spec_mode" in
    0:*|1:dflash) ;;
    *) exit 2 ;;
esac
case "$dflash_selector" in
    0) ;;
    1) [[ $spec_mode == dflash* && $spec_mode != dflash-adaptive-wide && $spec_mode != dflash-confidence ]] || exit 2 ;;
    *) exit 2 ;;
esac
dflash_lookahead=${VYBFORGE_DFLASH2_LOOKAHEAD:-0}
case "$dflash_lookahead:$spec_mode" in
    0:*) ;;
    1:dflash|joint:dflash) [[ $dflash_copy == 0 && $dflash_selector == 0 ]] || exit 2 ;;
    *) exit 2 ;;
esac
if [[ $spec_mode == dflash* ]]; then
    dflash_checkpoint=${VYBFORGE_DFLASH2_CHECKPOINT:-}
    if [[ ! $dflash_checkpoint =~ ^/[A-Za-z0-9_./-]+$ ]]; then
        printf 'DFlash requires the path to the pinned draft checkpoint on both ranks\n' >&2
        exit 2
    fi
    dflash_revision=${VYBFORGE_DFLASH2_REVISION:-7d74cdd881ed7e32c31175984a67823127b66cfe}
    case "$dflash_revision" in
        7d74cdd881ed7e32c31175984a67823127b66cfe)
            dflash_sha=8931dc522be0aa31760a7463f8d2f8044fa3e6d40be2e87aa08e9fd17bfd6683
            ;;
        bf582e4eacc1810f76656d1811693ff6c6737d2a)
            dflash_sha=b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac
            ;;
        4d4e6faa8c02a378921d2a819f9c222e12e6fc4f)
            dflash_sha=ad025341c4ee1fc297b9f2bb95351c7ef5727d1232696b3e26c671d0faabc2a1
            ;;
        dae6d319510889a7f1ac5242d5b7fb2d5d95eb05)
            dflash_sha=3860c574465b7c7523896a22a3cc83dc4b9c14e019a6755061de2b8a4b061539
            ;;
        *) printf 'Unsupported DFlash2 checkpoint revision\n' >&2; exit 2 ;;
    esac
elif [[ $spec_mode == dspark* ]]; then
    dflash_checkpoint=${VYBFORGE_DSPARK_CHECKPOINT:-}
    if [[ ! $dflash_checkpoint =~ ^/[A-Za-z0-9_./-]+$ ]]; then
        printf 'DSpark requires the path to the pinned draft on both ranks\n' >&2
        exit 2
    fi
    dflash_revision=738c283a7e860d7dafce5785161466bc556e5cae
    dflash_sha=ba9fa654442311204a522afd59b0e37ad46aeb686ef41be768b0155970db66d2
fi

dfly2_checkpoint=
if [[ $spec_mode == dfly2* ]]; then
    dfly2_checkpoint=${VYBFORGE_DFLY2_GGUF:-/tmp/vybforge-dfly2-07c46b4b/model.gguf}
    [[ $dfly2_checkpoint =~ ^/[A-Za-z0-9_./-]+$ ]] || exit 2
    dfly2_sha=996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673
    dfly2_revision=07c46b4bab7f1f73e71c4dbcbade6e6485707219
fi

dfly2_proposal_head=${VYBFORGE_DFLY2_PROPOSAL_HEAD:-corrected}
case "$spec_mode:$dfly2_proposal_head" in
    *:corrected|dfly2*:body|dfly2*:q4) ;;
    *) exit 2 ;;
esac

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
head_packed=${VYBFORGE_DEVICE_HEAD_PACKED:-0}
case "$fast_plan" in 0|1) ;; *) exit 2 ;; esac
load_pipeline=${VYBFORGE_DEVICE_LOAD_PIPELINE:-0}
load_order=${VYBFORGE_DEVICE_LOAD_ORDER:-expert}
case "$load_order:$load_pipeline" in expert:*|physical:1) ;; *) exit 2 ;; esac
case "$load_pipeline" in 0|1) ;; *) exit 2 ;; esac
dsa_layout=${VYBFORGE_DEVICE_DSA_LAYOUT:-replicated}
dsa_overlap=${VYBFORGE_DEVICE_DSA_OVERLAP:-0}
dsa_batch=${VYBFORGE_DEVICE_DSA_BATCH:-0}
dsa_panel=${VYBFORGE_DEVICE_DSA_PANEL:-0}
case "$dsa_panel:$dsa_batch" in 0:[01]|1:1) ;; *) exit 2 ;; esac
case "$dsa_overlap" in 0|1) ;; *) exit 2 ;; esac
case "$dsa_layout" in
    replicated) ;;
    head-sharded) [[ $layout == coalesced ]] || exit 2 ;;
    *) exit 2 ;;
esac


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
stage="/tmp/vybforge-device-$run"
artifacts=${VYBFORGE_DEVICE_ARTIFACTS:-"$root/artifacts/tp2/$run"}
mkdir -p "$(dirname "$artifacts")"
mkdir "$artifacts"
git rev-parse HEAD >"$artifacts/commit"
git status --short >"$artifacts/source-status"
printf "%s\n" "$kda_layout" >"$artifacts/kda-layout"
printf "%s\n" "$dsa_layout" >"$artifacts/dsa-layout"
printf "%s\n" "$dsa_overlap" >"$artifacts/dsa-overlap"
printf "%s\n" "$dsa_batch" >"$artifacts/dsa-batch"
printf "%s\n" "$dsa_panel" >"$artifacts/dsa-panel"
printf "%s\n" "$load_pipeline" >"$artifacts/load-pipeline"
printf "%s\n" "$load_order" >"$artifacts/load-order"
printf "%s\n" "$fast_plan" >"$artifacts/fast-plan"
printf "%s\n" "$stack_replay" >"$artifacts/stack-replay"
printf "%s\n" "$head_packed" >"$artifacts/head-packed"
head_precast=${VYBFORGE_DEVICE_HEAD_PRECAST:-0}
case "$head_precast" in 0|1) ;; *) exit 2 ;; esac
printf '%s\n' "$head_precast" >"$artifacts/head-precast"

printf "%s\n" "$shared_overlap" >"$artifacts/shared-overlap"
printf '%s\n' "$attn_prefetch" >"$artifacts/attn-prefetch"
printf "%s\n" "$shared_shards" >"$artifacts/shared-shards"
printf "%s\n" "$ffn_split_exchange" >"$artifacts/ffn-split-exchange"
printf "%s\n" "$shared_packed" >"$artifacts/shared-packed"
printf "%s:%s\n" "$router_stage" "$router_warps" >"$artifacts/router-mode"
printf "%s\n" "$router_products" >"$artifacts/router-products"
printf "%s\n" "$route_prefix" >"$artifacts/route-prefix"
printf "%s\n" "$kda_beta_stage" >"$artifacts/kda-beta-stage"
printf "%s\n" "$exl3_prefetch" >"$artifacts/exl3-prefetch"
printf "%s\n" "$exl3_warp_load" >"$artifacts/exl3-warp-load"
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
printf '%s\n' "$spec_mode" >"$artifacts/spec-mode"
printf '%s\n' "$exl3_warp_hadamard" >"$artifacts/exl3-warp-hadamard"
if [[ -n $dflash_checkpoint ]]; then
    printf '%s  %s\n' "$dflash_sha" "$dflash_checkpoint" >"$artifacts/draft.sha256"
    printf '%s\n' "$dflash_revision" >"$artifacts/draft-revision"
    printf '%s\n' "$dflash_selector" >"$artifacts/draft-selector"
    printf '%s\n' "$dflash_mma" >"$artifacts/draft-mma"
    printf '%s\n' "$dflash_q4_mlp" >"$artifacts/draft-q4-mlp"
    printf '%s\n' "$dflash_q4_query_output" >"$artifacts/draft-q4-query-output"
    printf "%s\n" "${VYBFORGE_DFLASH2_VOCAB_Q4:-0}" >"$artifacts/draft-vocab-q4"
    printf '%s\n' "$dflash_mlp_shards" >"$artifacts/draft-mlp-shards"
    printf '%s\n' "$dflash_k4" >"$artifacts/draft-k4"
    printf '%s\n' "$dflash_margin_trace" >"$artifacts/draft-margin-trace"
    printf '%s\n' "$dflash_copy" >"$artifacts/draft-copy"
    printf '%s\n' "$dflash_lookahead" >"$artifacts/draft-lookahead"
fi

if [[ -n $dfly2_checkpoint ]]; then
    printf '%s  %s\n' "$dfly2_sha" "$dfly2_checkpoint" >"$artifacts/draft.sha256"
    printf '%s\n' "$dfly2_revision" >"$artifacts/draft-revision"
    printf '%s\n' "$dfly2_proposal_head" >"$artifacts/draft-proposal-head"
fi

kernels=(kda_decode glm_kda_batch dsa_mla bfgemm glm_bf16_row layer glm_shared_ffn glm_route_select exl3 exl3mv glm_exl3_stage glm_exl3_stage_pair glm_exl3_stage_trellis glm_exl3_stage_fused glm_exl3_stage_fused_wide glm_exl3_stage_fused_reduce glm_exl3_stage_fused_reduce2 glm_exl3_stage_fused_reduce16 lm_head)
if [[ -n $dflash_checkpoint ]]; then
    kernels+=(glm_dflash_block)
    if [[ $dflash_q4_mlp != 0 ]]; then kernels+=(glm_dflash_q4); fi
    if [[ $dflash_mma == 1 ]]; then
        kernels+=(glm_dflash_mma)
    fi
fi
if [[ -n $dfly2_checkpoint ]]; then
    kernels+=(glm_dfly2_attention glm_dfly2_moe glm_dfly2_hc glm_dfly2_correction)
fi
ptx=()
for kernel in "${kernels[@]}"; do ptx+=("native/build/$kernel.ptx"); done
if [[ $attn_prefetch == 1 ]]; then ptx+=(native/build/glm_attention_prefetch.ptx); fi
if [[ ${dflash_revision:-} == dae6d319510889a7f1ac5242d5b7fb2d5d95eb05 ]]; then
    ptx+=(native/build/glm_dflash_block_long.ptx)
fi
sm121=${VYBFORGE_DEVICE_SM121:-0}
case "$sm121" in 0|1) ;; *) exit 2 ;; esac
printf '%s\n' "$sm121" >"$artifacts/sm121"
bundle=$(mktemp "/tmp/vybforge-device-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json,tokenizer}/*.vyb native/gguf/gguf_index.vyb \
    native/host/{glm_device_generate,glm_bench,glm_bench_metrics}.vyb native/exl3/map.bin "${ptx[@]}"
sha256sum "$bundle" "${ptx[@]}" >"$artifacts/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w "${TP_DEVICE_LOCK_WAIT:-1200}" 8
for node in "$rank0" "$rank1"; do
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    if [[ ${actual%% *} != "$toolchain_hash" ]]; then
        printf 'Compiler digest mismatch on %s\n' "$node" >&2
        exit 3
    fi
    if [[ -n $dflash_checkpoint ]]; then
        actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $dflash_checkpoint")
        if [[ ${actual%% *} != "$dflash_sha" ]]; then
            printf 'Draft digest mismatch on %s for revision %s\n' "$node" "$dflash_revision" >&2
            exit 3
        fi
    fi
    if [[ -n $dfly2_checkpoint ]]; then
        actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $dfly2_checkpoint")
        if [[ ${actual%% *} != "$dfly2_sha" ]]; then
            printf 'DFly2 digest mismatch on %s for revision %s\n' "$node" "$dfly2_revision" >&2
            exit 3
        fi
    fi
    if [[ -n $aot_runtime_sha ]]; then
        actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/runtime/vyb_runtime.c")
        if [[ ${actual%% *} != "$aot_runtime_sha" ]]; then
            printf 'AOT runtime digest mismatch on %s\n' "$node" >&2
            exit 3
        fi
        printf '%s\n' "$actual" >"$artifacts/$node.runtime.sha256"
        ssh -o ConnectTimeout=5 "$node" "cat $toolchain/runtime.commit" >"$artifacts/$node.runtime.commit"
        grep -Eq '^[0-9a-f]{40}$' "$artifacts/$node.runtime.commit"
    fi
    ssh -o ConnectTimeout=5 "$node" "mkdir -p $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
    if [[ $sm121 == 1 ]]; then
        ssh -o ConnectTimeout=5 "$node" "cd $stage && bash -s" <scripts/device_assemble_sm121.sh \
            >"$artifacts/$node.sm121.sha256"
    fi
done

if [[ $sm121 == 1 ]]; then cmp "$artifacts/$rank0.sm121.sha256" "$artifacts/$rank1.sm121.sha256"; fi

rank_env=(
    "VYB_STDLIB=$toolchain/stdlib"
    "VYBFORGE_DEVICE_SM121=$sm121"
    "VYBFORGE_DEVICE_BF16_LAYOUT=$layout"
    "VYBFORGE_DEVICE_KDA_LAYOUT=$kda_layout"
    "VYBFORGE_DEVICE_DSA_LAYOUT=$dsa_layout"
    "VYBFORGE_DEVICE_DSA_OVERLAP=$dsa_overlap"
    "VYBFORGE_DEVICE_DSA_BATCH=$dsa_batch"
    "VYBFORGE_DEVICE_DSA_PANEL=$dsa_panel"
    "VYBFORGE_DEVICE_LOAD_PIPELINE=$load_pipeline"
    "VYBFORGE_DEVICE_LOAD_ORDER=$load_order"
    "VYBFORGE_DEVICE_FAST_PLAN=$fast_plan"
    "VYBFORGE_DEVICE_STACK_REPLAY=$stack_replay"
    "VYBFORGE_DEVICE_HEAD_PACKED=$head_packed"
    "VYBFORGE_DEVICE_HEAD_PRECAST=$head_precast"
    "VYBFORGE_DEVICE_SHARED_OVERLAP=$shared_overlap"
    "VYBFORGE_DEVICE_ATTN_PREFETCH=$attn_prefetch"
    "VYBFORGE_DEVICE_SHARED_SHARDS=$shared_shards"
    "VYBFORGE_DEVICE_FFN_SPLIT_EXCHANGE=$ffn_split_exchange"
    "VYBFORGE_DEVICE_ROUTER_STAGE=$router_stage"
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
    "VYBFORGE_DEVICE_KDA_COMPACT=$kda_compact"
    "VYBFORGE_DEVICE_KDA_RECOMPUTE=$kda_recompute"
    "VYBFORGE_DEVICE_KDA_PACKED=$kda_packed"
    "VYBFORGE_DEVICE_KDA_PACKED_PAIRS=$kda_packed_pairs"
    "VYBFORGE_DEVICE_KDA_PACK_OUT=$kda_pack_out"
    "VYBFORGE_DEVICE_KDA_OVERLAP=$kda_overlap"
    "VYBFORGE_DEVICE_SPEC_MODE=$spec_mode"
    "VYBFORGE_DFLY2_GGUF=$dfly2_checkpoint"
    "VYBFORGE_DFLY2_PROPOSAL_HEAD=$dfly2_proposal_head"
    "VYBFORGE_DEVICE_MTP_PROBE=$mtp_probe"
    "VYBFORGE_DEVICE_MTP_VERIFY_GPU=$mtp_gpu_verify"
    "VYBFORGE_DFLASH2_CHECKPOINT=$dflash_checkpoint"
    "VYBFORGE_DFLASH2_REVISION=${dflash_revision:-}"
    "VYBFORGE_DSPARK_CHECKPOINT=$dflash_checkpoint"
    "VYBFORGE_DFLASH2_SELECTOR=$dflash_selector"
    "VYBFORGE_DFLASH2_MMA=$dflash_mma"
    "VYBFORGE_DFLASH2_Q4_MLP=$dflash_q4_mlp"
    "VYBFORGE_DFLASH2_Q4_QUERY_OUTPUT=$dflash_q4_query_output"
    "VYBFORGE_DFLASH2_VOCAB_Q4=${VYBFORGE_DFLASH2_VOCAB_Q4:-0}"
    "VYBFORGE_DFLASH2_MLP_SHARDS=$dflash_mlp_shards"
    "VYBFORGE_DFLASH2_K4=$dflash_k4"
    "VYBFORGE_DFLASH2_MARGIN_TRACE=$dflash_margin_trace"
    "VYBFORGE_DFLASH2_COPY=$dflash_copy"
    "VYBFORGE_DFLASH2_LOOKAHEAD=$dflash_lookahead"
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
    "VYBFORGE_DEVICE_PROFILE=${VYBFORGE_DEVICE_PROFILE:-0}"
    "VYBFORGE_DEVICE_NSYS=$trace"
    "VYBFORGE_DEVICE_HTTP=$http"
    "VYBFORGE_DEVICE_HTTP_REQUESTS=$request_budget"
    "VYBFORGE_DEVICE_HTTP_PORT=$http_port"
    "VYBFORGE_DEVICE_PEER_PORT=$peer_port"
    "VYBFORGE_DEVICE_RIGHT_ADDRESS=$right_address"
    "VYBFORGE_DEVICE_WORKLOAD=$workload"
    "VYBFORGE_DEVICE_GENERATE_TOKENS=$limit"
    "PORT=$port"
    "PEER_IP=$peer"
    "NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0"
    "NCCL_SOCKET_IFNAME=enp1s0f0np0"
)
if [[ -n $dfly2_checkpoint ]]; then rank_env+=(VYBFORGE_DEVICE_DSA_DONATE=1); fi
rank_program=(
    "$toolchain/build/vyb"
    --module-path native/glm53
    --module-path native/gguf
    --module-path native/tensor
    --module-path native/torchload
    --module-path native/json
    --module-path native/tokenizer
    --module-path "$toolchain/stdlib/network"
    --module-path "$toolchain/bindings/cuda"
    native/host/glm_device_generate.vyb
)

if [[ -n $aot_runtime_sha ]]; then
    # Keep Vyb module symbols such as io.open out of the executable
    # dynamic symbol table so CUDA and NCCL resolve the libc interfaces.
    symbol_map=aot-executable-symbols.map
    printf -v native_build '%q ' timeout 300s env "VYB_STDLIB=$toolchain/stdlib" \
        "${rank_program[@]}" --build "$stage/glm_device_aot" --link cuda --link nccl \
        --link "-Wl,--version-script=$stage/$symbol_map"
    for node in "$rank0" "$rank1"; do
        ssh -o ConnectTimeout=5 "$node" "cd $stage && printf '%s\n' '{ local: *; };' >$symbol_map && $native_build" \
            >"$artifacts/$node.aot-build.log" 2>&1
        ssh -o ConnectTimeout=5 "$node" "sha256sum $stage/glm_device_aot $stage/$symbol_map" \
            >"$artifacts/$node.aot.sha256"
        ssh -o ConnectTimeout=5 "$node" "nm -D --defined-only $stage/glm_device_aot" \
            >"$artifacts/$node.aot-exports.log"
        [[ ! -s "$artifacts/$node.aot-exports.log" ]]
    done
    rank_program=("$stage/glm_device_aot")
fi

# Clean up only the timeout groups launched in this run's staging directory.
# A faulted rank can leave its peer blocked inside a CUDA collective.
stop_device_pair() {
    local node pid
    local stop_pids=()
    for node in "$rank0" "$rank1"; do
        ssh -o ConnectTimeout=5 "$node" "bash -s -- $remote_stage" <<'STOP_RANK' &
stage=$1
IFS= read -r pid <"$stage/run.pid" || exit 0
[[ $pid =~ ^[0-9]+$ && $pid -gt 1 ]] || exit 0
owns_group() {
    [[ $(readlink "/proc/$pid/cwd") == "$stage" && $(ps -o comm= -p "$pid") == timeout ]]
}
owns_group || exit 0
kill -TERM -- "-$pid" 2>/dev/null || exit 0
for ((attempt = 0; attempt < 4; attempt++)); do
    kill -0 -- "-$pid" 2>/dev/null || exit 0
    sleep 1
done
owns_group && kill -KILL -- "-$pid" 2>/dev/null
exit 0
STOP_RANK
        stop_pids+=("$!")
    done
    for pid in "${stop_pids[@]}"; do wait "$pid" || true; done
}

pids=()
pair_active=1
printf -v remote_stage '%q' "$stage"
cleanup_device_pair() {
    local result=$? pid
    if ((pair_active)); then
        stop_device_pair
        for pid in "${pids[@]}"; do
            kill "$pid" 2>/dev/null || true
            wait "$pid" || true
        done
        tail -n 12 "$artifacts"/rank{0,1}.log || true
    fi
    return "$result"
}
trap cleanup_device_pair EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

rank=0
for node in "$rank0" "$rank1"; do
    profile_cmd=()
    if [[ $trace == 1 ]]; then
        profile_cmd=(
            nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node
            --capture-range=cudaProfilerApi --capture-range-end=stop "--output=$stage/rank$rank"
        )
    fi
    printf -v launch '%q ' timeout -k 30s 2400s env "${rank_env[@]}" "RANK=$rank" "${profile_cmd[@]}" "${rank_program[@]}"
    ssh -o ConnectTimeout=5 "$node" "cd $remote_stage && printf '%s\n' \"\$\$\" >run.pid && exec $launch" \
        >"$artifacts/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 ]]; then sleep 4; fi
    rank=$((rank + 1))
done
rc=0
if [[ $http == 1 ]]; then
    deadline=$((SECONDS + 1500))
    until grep -q '^GLM_DEVICE_SERVER_READY rank=0 ' "$artifacts/rank0.log" &&
          grep -q '^GLM_DEVICE_SERVER_READY rank=1 ' "$artifacts/rank1.log"; do
        if (( SECONDS >= deadline )) || ! kill -0 "${pids[0]}" || ! kill -0 "${pids[1]}"; then
            exit 4
        fi
        sleep 6
    done
    for case in "${workloads[@]}"; do
        trials=3
        if [[ $case == *-context ]]; then trials=1; fi
        for ((trial = 1; trial <= trials; trial++)); do
            trace="$case-$trial.json"
            if ! ssh -o ConnectTimeout=5 "$rank0"                 "cd $stage && env VYB_STDLIB=$toolchain/stdlib VYBFORGE_BENCH_WORKLOAD=$case VYBFORGE_BENCH_MODE=$bench_mode VYBFORGE_BENCH_PORT=$http_port VYBFORGE_BENCH_TRACE=$stage/$trace $toolchain/build/vyb --module-path native/json --module-path native/tokenizer --module-path $toolchain/stdlib/network native/host/glm_bench.vyb"\
                | tee "$artifacts/$case-$trial.client.log"; then
                scp -q "$rank0:$stage/$trace" "$artifacts/$trace" || true
                exit 4
            fi
            scp -q "$rank0:$stage/$trace" "$artifacts/$trace" || exit 4
        done
    done
fi
for pid in "${pids[@]}"; do wait "$pid" || exit 4; done
pair_active=0
if [[ $trace == 1 ]]; then
    scp -q "$rank0:$stage/rank0.nsys-rep" "$artifacts/rank0.nsys-rep" || rc=1
    scp -q "$rank1:$stage/rank1.nsys-rep" "$artifacts/rank1.nsys-rep" || rc=1
fi
tail -n 12 "$artifacts"/rank{0,1}.log
for rank in 0 1; do
    if [[ $http == 1 ]]; then
        grep -q "^GLM_DEVICE_SERVER_DONE rank=$rank request=$request_budget " "$artifacts/rank$rank.log" || rc=1
    else
        grep -q "^GLM_DEVICE_GENERATE_DONE rank=$rank " "$artifacts/rank$rank.log" || rc=1
    fi
done
exit "$rc"
