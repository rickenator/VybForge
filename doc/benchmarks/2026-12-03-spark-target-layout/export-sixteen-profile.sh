#!/usr/bin/env bash
set -euo pipefail
tag=device-lookup-sixteen-profile-v1
remote=/tmp/vybforge-$tag
data=$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201/$tag
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for rank in 0 1; do
    ssh -x "${nodes[$rank]}" "cd $remote && nsys export --type sqlite --output rank$rank.sqlite rank$rank.nsys-rep"
    scp -q "${nodes[$rank]}:$remote/rank$rank.sqlite" "$data/"
done
cd "$(cat /tmp/vybforge-batched-experts.path)"
python3 doc/benchmarks/2026-12-03-spark-dflash/account_block_trace.py --target-only --all "$data"/rank{0,1}.sqlite | tee "$data/critical-path.txt"
