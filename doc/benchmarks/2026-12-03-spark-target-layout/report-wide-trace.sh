#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ! -d $1 ]]; then
    printf "Usage: %s PROFILE_ARTIFACT_DIRECTORY [lookup|draft]\n" "$0" >&2
    exit 2
fi
mode=${2:-lookup}
case "$mode" in
    lookup) marker=GLM_DEVICE_LOOKUP_PROFILE; phase=(--target-only) ;;
    draft) marker=GLM_DEVICE_DFLASH_PROFILE; phase=() ;;
    *) exit 2 ;;
esac
data=$(realpath "$1")
tag=${data##*/}
if [[ ! $tag =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf "Invalid paired run tag %s\n" "$tag" >&2
    exit 2
fi
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
analyzer="$repo/doc/benchmarks/2026-12-03-spark-dflash/account_block_trace.py"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/rank0.sqlite" "$scratch/rank1.sqlite"; rmdir "$scratch"' EXIT
remote=/tmp/vybforge-device-$tag
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
if ! ssh -x "${nodes[0]}" "test -f $remote/rank0.nsys-rep"; then
    remote=/tmp/vybforge-$tag
fi

for rank in 0 1; do
    local_hash=$(sha256sum "$data/rank$rank.nsys-rep")
    remote_hash=$(ssh -x "${nodes[$rank]}" "sha256sum $remote/rank$rank.nsys-rep")
    [[ ${local_hash%% *} == "${remote_hash%% *}" ]]
    # The report must be exported by the recorder version or newer.
    ssh -x "${nodes[$rank]}" "nsys export --force-overwrite=true --type sqlite --output $remote/rank$rank.sqlite $remote/rank$rank.nsys-rep"
    scp -q "${nodes[$rank]}:$remote/rank$rank.sqlite" "$scratch/"
    grep -aF "$marker rank=$rank " "$data/rank$rank.log"
done
(cd "$data" && sha256sum rank{0,1}.nsys-rep > trace.sha256)
python3 "$analyzer" "${phase[@]}" --all --collectives --exclusive "$scratch"/rank{0,1}.sqlite |
    tee "$data/critical-path.txt"
