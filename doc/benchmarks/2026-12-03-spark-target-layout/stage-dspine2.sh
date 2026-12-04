#!/usr/bin/env bash
set -euo pipefail
revision=2c0a63b99802d00a2f2786adb809b5e5abb47567
expected=2987dd110a43d09dd0caf71f308e3b586bd10504eb13b553091cbfe131edc55e
directory=/tmp/vybforge-dspine2-2c0a63b
checkpoint="$directory/model.safetensors"
mkdir -p "$directory"
if [[ ! -f $checkpoint ]]; then
    base="https://huggingface.co/0xSero/GLM-5.3-Flash-DSpine/resolve/$revision"
    curl --fail --silent --show-error --location --retry 3 --max-time 720 \
        "$base/model.safetensors" -o "$checkpoint.partial"
    printf '%s  %s\n' "$expected" "$checkpoint.partial" | sha256sum -c
    mv "$checkpoint.partial" "$checkpoint"
fi
printf '%s  %s\n' "$expected" "$checkpoint" | sha256sum -c

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
stage_rank() {
    local node=$1
    if ! ssh -o ConnectTimeout=5 "$node" "test -f $checkpoint"; then
        ssh -o ConnectTimeout=5 "$node" "mkdir -p $directory"
        scp -q "$checkpoint" "$node:$checkpoint.partial"
        ssh -o ConnectTimeout=5 "$node" "set -e
            printf '%s  %s\n' $expected $checkpoint.partial | sha256sum -c
            mv $checkpoint.partial $checkpoint"
    fi
    ssh -o ConnectTimeout=5 "$node" \
        "printf '%s  %s\n' $expected $checkpoint | sha256sum -c"
}

stage_rank lefty.tail62b3b3.ts.net &
left=$!
stage_rank righty.tail62b3b3.ts.net &
right=$!
status=0
wait "$left" || status=1
wait "$right" || status=1
exit "$status"
