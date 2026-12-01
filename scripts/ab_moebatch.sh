#!/usr/bin/env bash
# ab_moebatch.sh -- interleaved serving A/B for P6_MOE_BATCH, with the NaN probes riding along.
#
#   arm A = P6_MOE_BATCH=0 (production default)
#   arm B = P6_MOE_BATCH=1 (batched expert path)
#
# Interleaved A B A B ... because the step time on this pair has run-to-run spread of 40% (serve_rss0 vs
# serve_rss0_repeat, same config), so a block of A then a block of B measures the drift as much as the arm.
# Serving mode: DIGEST=0 SERVE_DUMP=0, 16 GB bf16 cache (the only budget that reproduces the reference
# chain -- 12 GB refuses tensors and shifts rounding by 1e-6).
#
# Every B leg is also a 45-layer P6_MOE_BATCH=1 run with the NaN probes armed, so this doubles as the
# NaN hunt: if MOEB_ACCNAN or MOEB_PROBE1 appears in any leg, the loop stops and prints it, because the
# fault is intermittent (see doc/RT-NAN-FINDING.md) and a clean leg proves nothing.
#
# Gates printed per leg: TP_RANK_ENV's moebatch value (the harness trap: a knob not forwarded is silently
# inert), CHAIN_OK, t1 ms for both ranks, and the MOEB_E0/MOEB_SKIP decline counts.
#
# Usage: scripts/ab_moebatch.sh [REPS] [NLAY] [NSTEPS]     (default 3 45 2)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
REPS="${1:-3}"
NLAY="${2:-45}"
NSTEPS="${3:-2}"
export SERVE_DUMP=0 DIGEST=0 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 VRAM_GB=82 VRAM_OD=0 IDX_REFRESH=0 \
       P6_FPROJ_NOSYNC=1 GX_DIR=/srv/models/glm53-checkpoint

t1_of() {  # $1 = artifacts dir
  grep -h '^SEC STEP t=1' "$1"/rank0.log 2>/dev/null | sed -E 's/.* ms=([0-9]+).*/\1/' | head -1
}
probes_of() {  # $1 = artifact stamp, prints any probe lines
  grep -hE 'MOEB_ACCNAN|MOEB_PROBE1' "$ROOT/artifacts/tp2/$1"/rank*.log 2>/dev/null
}

declare -a A_T1=() B_T1=()
TS_L=lefty.tail62b3b3.ts.net
TS_R=righty.tail62b3b3.ts.net

# GPU telemetry sampler. The A/B's slow mode (12.2-12.6 s vs 8.4-9.2 s, in BOTH arms) is not in the fill or
# the checkpoint reads -- those match to a few percent across legs (t0 49-66 s, GXREAD readMs 69-75 s) -- it
# is inside step 1 and shows up as syncMs 3,408 vs 381 in one leg and as the attention window in another.
# Clocks and temperature are the discriminator (throttle vs a second tenant vs allocator behaviour), and they
# cannot be recovered after the run, so sample them while it runs.
sampler() {  # $1 host  $2 outfile
  # scripts/node_probe.sh prints one G (GPU) and one H (host) line per second on the node itself, so a
  # single file answers both questions. It is staged to /tmp once before the loop: the repo copy is also
  # rsynced to /srv/models/vybforge/scripts by tp_pair, but that happens inside the leg, after this starts.
  ssh -o ConnectTimeout=8 -o IdentitiesOnly=yes "$1" 'bash /tmp/node_probe.sh' > "$2" 2>/dev/null
}
gpu_summary() {  # $1 probe file
  [ -s "$1" ] || { echo "no samples"; return; }
  awk '
    $1=="G" { c=$6+0; if (c>0) { if (mn==""||c<mn) mn=c; if (mx==""||c>mx) mx=c }
              if ($3+0>pw) pw=$3+0; if ($4+0>tm) tm=$4+0 }
    $1=="H" { if (cf=="") { cf=$3+0; t0=$2 } cl=$3+0; t1=$2;
              if (mi==""||$4+0<mi) mi=$4+0; if (maj=="") maj=$6+0 }
    END { printf "gpu pclk=%s..%sMHz pwr_max=%sW temp_max=%sC | host cpu_ticks %s->%s (%s..%s) cached_min=%sKB", mn, mx, pw, tm, cf, cl, t0, t1, mi }
  ' "$1"
}

for h in "$TS_L" "$TS_R"; do
  scp -q "$ROOT/scripts/node_probe.sh" "$h:/tmp/node_probe.sh" || echo "   probe stage FAILED on $h"
done

for i in $(seq 1 "$REPS"); do
  for arm in A B; do
    if [ "$arm" = A ]; then mb=0; else mb=1; fi
    stamp="abmb_${arm}_${i}_$(date +%H%M%S)"
    d="$ROOT/artifacts/tp2/$stamp"
    mkdir -p "$d"
    echo "== arm=$arm moebatch=$mb rep=$i stamp=$stamp"
    sampler "$TS_L" "$d/gpu_lefty.csv" & SPID_L=$!
    sampler "$TS_R" "$d/gpu_righty.csv" & SPID_R=$!
    P6_MOE_BATCH=$mb bash "$ROOT/scripts/hx_run.sh" pair "$NLAY" "$NSTEPS" "$stamp" > /tmp/abmb_${arm}_${i}.txt 2>&1
    kill "$SPID_L" "$SPID_R" 2>/dev/null; wait "$SPID_L" "$SPID_R" 2>/dev/null
    echo "   gpu lefty: $(gpu_summary "$d/gpu_lefty.csv")"
    echo "   gpu righty: $(gpu_summary "$d/gpu_righty.csv")"
    echo -n "   env: "; grep -oE 'moebatch=[01]' "$d"/rank0.log 2>/dev/null | head -1
    echo -n "   chain: "; if grep -q 'digest=1' "$d"/rank0.log 2>/dev/null; then for f in "$d"/rank*_chain.txt; do [ -f "$f" ] && echo -n "$(basename "$f") md5=$(md5sum < "$f" | cut -c1-12) "; done; else echo -n "digest=0 (not gateable -- run with DIGEST=1 for a hash) "; fi; echo
    echo "   CHAIN_OK legs: $(grep -lc '^CHAIN_OK' "$d"/rank*.log 2>/dev/null | wc -l)/2"
    echo "   declines: E0=$(grep -hc 'MOEB_E0' "$d"/rank*.log 2>/dev/null | paste -sd+ | bc 2>/dev/null || echo '?')"
    if [ "$arm" = A ]; then A_T1+=("$(t1_of "$d")"); else B_T1+=("$(t1_of "$d")"); fi
    echo "   rank0 t1 ms: $(t1_of "$d")   rank1 t1 ms: $(grep -h '^SEC STEP t=1' "$d"/rank1.log 2>/dev/null | sed -E 's/.* ms=([0-9]+).*/\1/' | head -1)"
    hit=$(probes_of "$stamp")
    if [ -n "$hit" ]; then
      echo "BNAN_HIT in $stamp:"; printf '%s\n' "$hit"
      exit 0
    fi
  done
done
echo
echo "== medians (rank0 step-1 ms)"
printf '  A (moebatch=0): %s\n' "$(printf '%s\n' "${A_T1[@]}" | sort -n | awk '{a[NR]=$1} END{print (NR%2? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')"
printf '  B (moebatch=1): %s\n' "$(printf '%s\n' "${B_T1[@]}" | sort -n | awk '{a[NR]=$1} END{print (NR%2? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')"
printf '  legs A: %s\n  legs B: %s\n' "${A_T1[*]}" "${B_T1[*]}"
echo AB_DONE
