#!/usr/bin/env bash
set -euo pipefail
root=/tmp/vybforge-dspark-738c283a
expected=ba9fa654442311204a522afd59b0e37ad46aeb686ef41be768b0155970db66d2
printf '%s  %s\n' "$expected" "$root/model.safetensors" | sha256sum -c -
exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for node in "${nodes[@]}"; do
    ssh -o ConnectTimeout=5 "$node" "mkdir -p $root"
    scp -q "$root/model.safetensors" "$node:$root/model.safetensors.part"
    ssh -o ConnectTimeout=5 "$node" \
        "printf '%s  %s\n' '$expected' '$root/model.safetensors.part' | sha256sum -c - && mv $root/model.safetensors.part $root/model.safetensors"
done
for node in "${nodes[@]}"; do
    printf '%s\n' "$node"
    ssh -o ConnectTimeout=5 "$node" "python3 - $root/model.safetensors /srv/models/glm53-checkpoint" <<'PY'
import hashlib
import json
from pathlib import Path
import sys


def digest(path: Path, tensor: str) -> str:
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        index = json.loads(stream.read(size))
        start, end = index[tensor]["data_offsets"]
        stream.seek(8 + size + start)
        full = hashlib.sha256()
        while start < end:
            block = stream.read(min(8 * 1024 * 1024, end - start))
            if not block:
                raise ValueError(f"Truncated tensor {tensor}")
            full.update(block)
            start += len(block)
    return full.hexdigest()


draft, target = map(Path, sys.argv[1:])
index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
for name, original in (
    ("embed_tokens.weight", "model.language_model.embed_tokens.weight"),
    ("lm_head.weight", "lm_head.weight"),
):
    candidate = digest(draft, name)
    reference = digest(target / index[original], original)
    print(f"{name} draft={candidate} target={reference} equal={int(candidate == reference)}")
    if candidate != reference:
        raise SystemExit(3)
PY
done
