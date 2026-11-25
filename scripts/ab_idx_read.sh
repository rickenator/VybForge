#!/usr/bin/env bash
# Interleaved A/B for VYBFORGE_IDX_REFRESH: the index re-read is 15.6 MB per token and its
# value is never used, but a single-run comparison cannot settle it because this machine's
# variance on identical source is 5x. So: same binary, same knobs, alternate 1/0 back to back,
# three pairs, and compare the PROLOGUE (SEC steppre), which is what the line actually costs.
set -u
cd /home/rick/Projects/VybForge || exit 9
STAMP=${1:-m5a_idxab}
for r in 1 2 3; do
  for m in 1 0; do
    echo "== rep $r idx_refresh=$m"
    P6_BF16_ATTN=1 P6_BFCACHE_GB=16 IDX_REFRESH=$m \
      bash scripts/tp_pair.sh single 6 2 "${STAMP}_r${r}_i${m}" > /tmp/${STAMP}_r${r}_i${m}.txt 2>&1
    echo "   rc=$?"
  done
done
echo "AB DONE"
