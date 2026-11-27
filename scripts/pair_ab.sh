#!/usr/bin/env bash
# pair_ab.sh -- interleaved A/B of the expert ownership table on the two-node pair.
#
# WHY: the pair's step time depends on page-cache state as much as on the code (STEP 85/86: a 71 GB slab and the
# page cache are the same memory on a unified-memory Spark, so the first run after a cold start is much slower
# than the second). A single treated run compared against a single control run measured 1.75x in the wrong
# direction purely from cache state. So: alternate the arms and compare the LAST step of each (all arms at the
# same floor), reporting experts/attn/ar for each rank.
#
# USAGE: OWNER=... bash scripts/pair_ab.sh P1 O1 O2 P2
#   a leg named P* runs with NO ownership table (parity split, stp=world)
#   a leg named O* runs with $OWNER (default /srv/models/vybforge/native/out/owner_census.txt)
#   every leg: VRAM_GB=78 full coverage, digests OFF, 6 steps -- so the last step is the settled floor
set -u
cd "$(dirname "$0")/.." || exit 1
OWNER="${OWNER:-/srv/models/vybforge/native/out/owner_census.txt}"
OUT="${OUT:-/tmp/pair_ab_summary.txt}"
NSTEPS="${NSTEPS:-6}"
LOCK=/tmp/vybforge_pair_ab.lock
exec 9>"$LOCK"
if ! flock -n 9; then echo "ABORT: another pair_ab.sh holds $LOCK"; exit 3; fi
: > "$OUT"
say() { echo "$@" | tee -a "$OUT"; }
last_step() { grep "SEC STEP" "$1" 2>/dev/null | tail -1 | sed 's/ syncs.*//'; }
for LEG in "$@"; do
  # S* = attention split ON (STEP 102), P* = attention split off (both ranks compute it), O* = owner table.
  ASPLIT=0; HSPLIT=0; OF=""
  # P* = both ranks compute attention and shared (control); S* = attention split; H* = shared split;
  # B* = both splits; O* = expert ownership table (STEP 100, negative).
  case "$LEG" in
    O*) OF="$OWNER" ;;
    P*) ;;
    S*) ASPLIT=1 ;;
    H*) HSPLIT=1 ;;
    B*) ASPLIT=1; HSPLIT=1 ;;
    *) echo "skip $LEG"; continue ;;
  esac
  say "=== LEG $LEG owner=${OF:-none} attn_split=$ASPLIT shared_split=$HSPLIT start=$(date +%H:%M:%S)"
  VRAM_GB=78 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=0 SERVE_DUMP=0 \
    GX_DIR=/srv/models/glm53-checkpoint OWNER_FILE="$OF" ATTN_SPLIT="$ASPLIT" SH_SPLIT="$HSPLIT" \
    bash scripts/tp_pair.sh pair 45 "$NSTEPS" "ab_$LEG" >>"$OUT" 2>&1
  for R in rank0 rank1; do
    L="artifacts/tp2/ab_$LEG/$R.log"
    say "  $LEG $R $(last_step "$L")"
    say "     $(grep -E 'VRAM_READY' "$L" 2>/dev/null | head -1 | cut -c1-60)"
    say "     $(grep -oE 'rshit=[0-9]+ rsmiss=[0-9]+' "$L" 2>/dev/null | tail -1)"
  done
done
say "PAIR_AB DONE -> $OUT"
