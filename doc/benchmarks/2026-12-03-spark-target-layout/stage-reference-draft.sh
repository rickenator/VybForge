#!/usr/bin/env bash
set -euo pipefail
revision=bf582e4eacc1810f76656d1811693ff6c6737d2a
expected=b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac
repo=models--incoai--GLM-5.3-Flash-DFlash2
suffix="hub/$repo/snapshots/$revision/model.safetensors"
stage=/tmp/vybforge-dflash-reference-bf582
image=sha256:8a5a36378ca82224ee1140549fc4a26a361637588d3640438258060769cd16fd
left=lefty.tail62b3b3.ts.net
right=righty.tail62b3b3.ts.net

exec 9>/tmp/vybforge_tppair.lock
flock -w 7200 9
ssh -x "$left" "mkdir -p $stage && if [[ ! -e $stage/model.safetensors ]]; then ln -s /srv/models/hf/$suffix $stage/model.safetensors; fi"
ssh -x "$right" "mkdir -p $stage"
if ! ssh -x "$right" "test -f $stage/model.safetensors"; then
    uid_gid=$(ssh -x "$right" 'printf "%s:%s\n" "$(id -u)" "$(id -g)"')
    [[ $uid_gid =~ ^[0-9]+:[0-9]+$ ]]
    ssh -x "$right" "docker run --rm --pull=never --network none --user $uid_gid --entrypoint /bin/cp -v glm53-hf:/hub-cache:ro -v $stage:/stage $image -L /hub-cache/$suffix /stage/model.safetensors.partial"
    ssh -x "$right" "printf '%s  %s\n' $expected $stage/model.safetensors.partial | sha256sum --check && mv $stage/model.safetensors.partial $stage/model.safetensors"
fi
for host in "$left" "$right"; do
    ssh -x "$host" "printf '%s  %s\n' $expected $stage/model.safetensors | sha256sum --check"
done
