#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    printf 'Usage: %s VYB_CHECKOUT RUNTIME_REVISION\n' "$0" >&2
    exit 2
fi
repo=$1
commit=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $commit =~ ^[0-9a-f]{40}$ ]]
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
compiler_sha=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
stage="/tmp/vybforge-aot-runtime-$commit"
bundle=$(mktemp /tmp/vybforge-aot-runtime.XXXXXXXX.tar)
git -C "$repo" archive "$commit" runtime include src/runtime/error_handling.cpp src/vre/intrinsics.cpp >"$bundle"
runtime_hash=$(git -C "$repo" show "$commit:runtime/vyb_runtime.c" | sha256sum)
runtime_sha=${runtime_hash%% *}

for node in lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net; do
    if ! ssh -o ConnectTimeout=5 "$node" "test -f $stage/runtime.commit"; then
        ssh -o ConnectTimeout=5 "$node" "mkdir -p $stage/build"
        scp -q "$bundle" "$node:$stage/runtime.tar"
        ssh -o ConnectTimeout=5 "$node" "set -e
            cd $stage
            tar -xf runtime.tar
            cp $toolchain/build/vyb build/vyb
            ln -s $toolchain/stdlib stdlib
            ln -s $toolchain/bindings bindings
            printf '%s\n' $commit >runtime.commit"
    fi
    ssh -o ConnectTimeout=5 "$node" "set -e
        cd $stage
        printf '%s  %s\n' $compiler_sha build/vyb $runtime_sha runtime/vyb_runtime.c | sha256sum -c
        grep -qx $commit runtime.commit"
done
printf 'TP_VYB_DIR=%s\nVYBFORGE_BENCH_AOT_RUNTIME_SHA=%s\n' "$stage" "$runtime_sha"
