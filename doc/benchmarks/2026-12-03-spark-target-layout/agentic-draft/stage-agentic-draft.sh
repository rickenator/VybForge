#!/usr/bin/env bash
set -euo pipefail

revision=4d4e6faa8c02a378921d2a819f9c222e12e6fc4f
expected=ad025341c4ee1fc297b9f2bb95351c7ef5727d1232696b3e26c671d0faabc2a1
stage=/tmp/vybforge-lablup-4d4e6faa
source=${1:-$stage/model.safetensors}
got=$(sha256sum "$source")
if [[ ${got%% *} != "$expected" ]]; then
    printf 'Draft checkpoint does not match revision %s\n' "$revision" >&2
    exit 2
fi

exec 9>/tmp/vybforge_tppair.lock
flock -w 7200 9
for host in lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net; do
    ssh -x "$host" "mkdir -p '$stage'"
    if ! ssh -x "$host" "test -f '$stage/model.safetensors'"; then
        temp=$(ssh -x "$host" "mktemp '$stage/checkpoint.XXXXXXXX'")
        scp -q "$source" "$host:$temp"
        ssh -x "$host" "printf '%s  %s\n' '$expected' '$temp' | sha256sum --check &&
            mv '$temp' '$stage/model.safetensors'"
    fi
    printf '%s ' "$host"
    ssh -x "$host" "printf '%s  %s\n' '$expected' '$stage/model.safetensors' | sha256sum --check"
done
