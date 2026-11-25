#!/usr/bin/env bash
# Phase 2 of the index-read A/B: 45 layers WITH the expert slab, pair mode -- the configuration
# where the prologue actually costs 4-5 s. The hypothesis from round 245 is that a full slab
# evicts the page cache, so the 15.6 MB index re-read becomes a real disk read per token. If
# that is true, IDX_REFRESH=0 must drop the prologue HERE and be invisible at 6 layers (it was).
set -u
cd /home/rick/Projects/VybForge || exit 9
STAMP=${1:-m5b_idxab45}
for r in 1 2; do
  for m in 1 0; do
    echo "== rep $r idx_refresh=$m (pair 45, slab)"
    P6_BF16_ATTN=1 P6_BFCACHE_GB=16 VRAM_GB=70 IDX_REFRESH=$m \
      bash scripts/tp_pair.sh pair 45 2 "${STAMP}_r${r}_i${m}" > /tmp/${STAMP}_r${r}_i${m}.txt 2>&1
    echo "   rc=$?"
  done
done
echo "AB45 DONE"
