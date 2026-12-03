#!/usr/bin/env bash
set -euo pipefail
root=$(cat /tmp/vybforge-batched-experts.path)
manifest="$root/doc/benchmarks/2026-12-03-spark-target-layout/checkpoint-exl3.sha256"
base=$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201
out="$base/device-exl3-checkpoint-hash-v1"
mkdir "$out"
cp "$manifest" "$out/"
exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
pids=()
for rank in 0 1; do
    ssh -x "${nodes[$rank]}" 'cd /srv/models/glm53-checkpoint && sha256sum -c -' \
        <"$manifest" >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in 0 1; do
    wait "${pids[$rank]}" || failed=1
    [[ $(grep -c '^model-.*[.]safetensors: OK$' "$out/rank$rank.log") == 83 ]] || failed=1
done
exit "$failed"
