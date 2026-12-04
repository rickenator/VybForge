#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in bf16|fp8) dense=$1 ;; *) exit 2 ;; esac
image=sha256:8a5a36378ca82224ee1140549fc4a26a361637588d3640438258060769cd16fd
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
prior="$base/live-tensorfold-reference-01"
tag="vybforge-tf-$dense-control-v1"
out="$base/device-$tag"
mkdir "$out"
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
hub_mounts=(/srv/models/hf glm53-hf)
stage="/tmp/$tag"
draft=/root/.cache/huggingface/hub/models--incoai--GLM-5.3-Flash-DFlash2/snapshots/bf582e4eacc1810f76656d1811693ff6c6737d2a

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
cleanup() {
    for node in "${nodes[@]}"; do
        ssh -x -o ConnectTimeout=5 "$node" "docker stop -t 5 $tag" >/dev/null 2>&1 || true
    done
}
trap cleanup EXIT

for rank in 0 1; do
    ssh -x "${nodes[rank]}" "docker image inspect $image --format '{{.Id}}' && mkdir $stage && mkdir $stage/cache" >"$out/rank$rank-image.log"
done
scp -q "$prior"/{code,math}.request.json "${nodes[0]}:$stage/"
for rank in 0 1; do
    command=(docker run --pull=never --rm --name "$tag" --gpus all --network host --ipc host
        --cap-add IPC_LOCK --device /dev/infiniband --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864
        -v "${hub_mounts[rank]}:/root/.cache/huggingface:ro" -v "$stage/cache:/cache"
        -v /srv/models/glm53-checkpoint:/vyb-checkpoint:ro
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
        -e CUDA_CACHE_PATH=/cache/cuda -e TRITON_CACHE_DIR=/cache/triton -e TORCH_HOME=/cache/torch
        -e TF_GLM_SHARED_PREFIX=0 -e TF_GLM_DENSE="$dense" -e TF_GLM_KV=bf16 -e TF_GLM_KDA_CHUNKED=0
        -e TF_GLM_COMM=roce -e TF_ROCE_MAX_KB=512 -e TF_GLM_MTP=auto -e TF_GLM_DFLASH_POLICY=fnc7:0.3
        -e TF_GLM_EXL3_LOADS=nc2 -e TF_GLM_L2PF=1
        -e NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 -e NCCL_SOCKET_IFNAME=enp1s0f0np0
        "$image" tensorfold serve /vyb-checkpoint --tp 2 --rank "$rank" --master 192.168.192.1
        --master-port 29581 --drafter "$draft" --context 512 --parallel 1 --max-tokens 160 --thinking)
    if ((rank == 0)); then
        command+=(--name GLM-5.3-Flash --host 127.0.0.1 --port 18091)
    fi
    printf -v remote '%q ' "${command[@]}"
    printf '%s\n' "$remote" >"$out/rank$rank.command"
    ssh -x -o ConnectTimeout=5 "${nodes[rank]}" "$remote" >"$out/rank$rank.log" 2>&1 &
done

url=http://127.0.0.1:18091/v1
ready=0
for ((attempt=0; attempt<450; attempt++)); do
    if ssh -x -o ConnectTimeout=5 "${nodes[0]}" "curl -fsS --max-time 3 $url/models" >"$out/models.json" 2>"$out/ready.log"; then
        ready=1
        break
    fi
    if ((attempt > 4)); then
        for rank in 0 1; do
            running=$(ssh -x "${nodes[rank]}" "docker inspect --format '{{.State.Running}}' $tag" 2>/dev/null || true)
            [[ $running == true ]] || exit 3
        done
    fi
    sleep 2
done
[[ $ready -eq 1 ]]

for workload in code math; do
    for attempt in 1 2 3; do
        ssh -x "${nodes[0]}" "curl -fSs --max-time 240 -H 'Content-Type: application/json' --data-binary @$stage/$workload.request.json $url/chat/completions" \
            >"$out/$workload-$attempt.json"
    done
done

python3 - "$out" <<'PY' | tee "$out/report.txt"
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
for workload, context in (("code", 60), ("math", 82)):
    rates = []
    for trial in range(1, 4):
        receipt = json.loads((root / f"{workload}-{trial}.json").read_text())
        usage = receipt["usage"]
        timing = receipt["tensorfold"]
        tokens = usage["completion_tokens"]
        decode = timing["decode_s"]
        assert usage["prompt_tokens"] == context and tokens == 160
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0
        assert receipt["choices"][0]["finish_reason"] == "length"
        assert timing["rounds"] > 0 and decode > 0
        rates.append(tokens / decode)
        print(f"{workload} run={trial} tokens={tokens} rounds={timing['rounds']} "
              f"tokens_per_round={timing['tokens_per_round']} "
              f"round_ms={1000 * decode / timing['rounds']:.3f} "
              f"server_decode_tokens_per_second={rates[-1]:.4f} token_sha={timing['token_sha']}")
    print(f"{workload} server_decode_median_tokens_per_second={statistics.median(rates):.4f}")
PY
