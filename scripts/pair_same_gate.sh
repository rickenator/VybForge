#!/usr/bin/env bash
# pair_same_gate.sh -- the gate STEP 111 requires: ONE process per mode, all three in the SAME window, digests ON,
# and the comparison done live from those three runs (never against a saved reference from an earlier hour).
#
#   gssingle  world=1 reference, VRAM_GB=0   (what the model computes with no split at all)
#   gsctl     pair, ATTN_SPLIT=0             (both ranks compute attention -- the control for the split)
#   gsspl     pair, ATTN_SPLIT=1             (attention split on)
#
# Compares logits three ways (single/ctl, single/spl, ctl/spl) and the chain `x` aggregate for each, then prints a
# verdict. Run: bash scripts/pair_same_gate.sh
set -u
cd "$(dirname "$0")/.." || exit 1
OUT=/tmp/gate_same.txt
: > "$OUT"
say() { echo "$@" | tee -a "$OUT"; }
export P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=1 SERVE_DUMP=0 GX_DIR=/srv/models/glm53-checkpoint

say "=== 1/3 single reference (world=1, VRAM_GB=0)"
VRAM_GB=0 bash scripts/tp_pair.sh single 45 2 gssingle >>"$OUT" 2>&1
say "=== 2/3 pair control (ATTN_SPLIT=0)"
VRAM_GB=78 ATTN_SPLIT=0 bash scripts/tp_pair.sh pair 45 2 gsctl >>"$OUT" 2>&1
say "=== 3/3 pair split (ATTN_SPLIT=1)"
VRAM_GB=78 ATTN_SPLIT=1 bash scripts/tp_pair.sh pair 45 2 gsspl >>"$OUT" 2>&1

for d in gssingle gsctl gsspl; do
  for f in artifacts/tp2/$d/*_logits.txt artifacts/tp2/$d/*_chain.txt; do
    [ -f "$f" ] && say "  $(basename "$d")/$(basename "$f"): $(wc -l < "$f") lines md5 $(md5sum < "$f" | cut -c1-8)"
  done
done

say "=== logits, three-way (rel tol 1e-6)"
for a in gssingle gsctl gsspl; do for b in gssingle gsctl gsspl; do
  [ "$a" = "$b" ] && continue
  la="artifacts/tp2/$a/single_logits.txt"; [ -f "$la" ] || la="artifacts/tp2/$a/rank0_logits.txt"
  [ -f "$la" ] || continue
  [[ "$a$b" == *"$b$a"* && "$a" > "$b" ]] && continue
  lb="artifacts/tp2/$b/single_logits.txt"; [ -f "$lb" ] || lb="artifacts/tp2/$b/rank0_logits.txt"
  [ -f "$lb" ] || continue
  say "--- $a vs $b"
  python3 scripts/tp_gate.py "$la" "$lb" --rel 1e-6 2>&1 | grep -E "rows compared|argmax|max rel|verdict" | sed 's/^/    /' >>"$OUT"
done; done

say "=== chain x aggregate (the R*H digest row) per run"
for d in gssingle gsctl gsspl; do
  for f in artifacts/tp2/$d/*_chain.txt; do
    [ -f "$f" ] || continue
    say "  $(basename "$d")/$(basename "$f"): $(grep -m1 '^x ' "$f" 2>/dev/null | cut -c1-90)"
  done
done
say "GATE DONE -> $OUT"
