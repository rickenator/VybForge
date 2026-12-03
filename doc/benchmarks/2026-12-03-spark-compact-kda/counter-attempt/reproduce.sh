#!/usr/bin/env bash
set -euo pipefail
out="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201/device-bf16-lossless-counters-v1"
mkdir "$out"
exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
stage=/tmp/vybforge-bf16-pairs-lossless2-v1
vyb=/srv/models/vybforge/toolchains/vyb-d78b0f69
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
pids=()
for rank in 0 1; do
    ssh -x -o BatchMode=yes -o ConnectTimeout=5 "${nodes[$rank]}"         "cd $stage && timeout -k 10s 180s env VYB_STDLIB=$vyb/stdlib VYBFORGE_BF16_PROBE_LOSSLESS=1 VYBFORGE_BF16_PAIRS_FIXTURE=$stage/input.bin RANK=$rank /usr/local/cuda/bin/ncu --launch-count 2 --kernel-name 'regex:^(glm_bf16_batch_p|glm_bf16_batch_two_lossless_p)$' --metrics 'dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum' --csv $vyb/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $vyb/stdlib/network --module-path $vyb/bindings/cuda native/host/test_glm_bf16_column_pairs.vyb"         >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
exit "$rc"
