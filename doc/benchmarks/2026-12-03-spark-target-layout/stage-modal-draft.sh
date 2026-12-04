#!/usr/bin/env bash
set -euo pipefail

revision=dae6d319510889a7f1ac5242d5b7fb2d5d95eb05
root=/tmp/vybforge-modal-dflash-dae6d31
expected=3860c574465b7c7523896a22a3cc83dc4b9c14e019a6755061de2b8a4b061539
source=$root/model.safetensors
mkdir -p "$root"
if [[ ! -f $source ]]; then
    curl --fail --silent --show-error --location --max-time 900 \
        "https://huggingface.co/modal-labs/GLM-5.3-Flash-DFlash/resolve/$revision/model.safetensors" \
        -o "$source.download"
    printf '%s  %s\n' "$expected" "$source.download" | sha256sum -c -
    mv "$source.download" "$source"
fi
printf '%s  %s\n' "$expected" "$source" | sha256sum -c -

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
for node in lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net; do
    if ssh -o ConnectTimeout=5 "$node" \
        "printf '%s  %s\n' '$expected' '$source' | sha256sum -c --status -"; then
        continue
    fi
    ssh -o ConnectTimeout=5 "$node" "mkdir -p '$root'"
    scp -q "$source" "$node:$source.part"
    ssh -o ConnectTimeout=5 "$node" \
        "printf '%s  %s\n' '$expected' '$source.part' | sha256sum -c - && mv '$source.part' '$source'"
done
