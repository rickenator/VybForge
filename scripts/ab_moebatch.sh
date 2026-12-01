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
sampler_start() {  # $1 host  $2 tag   -- launches ON the node, detached, logging there
  # Launched detached on the node and stopped explicitly, NOT streamed over an ssh channel: killing the local
  # ssh client leaves the remote loop running (the documented fleet trap), and the first version of this did
  # exactly that -- the A_1 file ran for 20 minutes, straight through B_1 and A_2, so later legs' samples were
  # written into an earlier leg's file. The remote PID goes in a file so the stop is exact.
  ssh -o ConnectTimeout=8 -o IdentitiesOnly=yes "$1" \
    "setsid nohup bash /tmp/node_probe.sh > /tmp/probe_$2.log 2>&1 < /dev/null & echo \$! > /tmp/probe_$2.pid" >/dev/null 2>&1
}
sampler_stop() {  # $1 host  $2 tag  $3 outfile
  ssh -o ConnectTimeout=8 -o IdentitiesOnly=yes "$1" \
    "p=\$(cat /tmp/probe_$2.pid 2>/dev/null); [ -n \"\$p\" ] && kill \$p 2>/dev/null; sleep 1; true" >/dev/null 2>&1
  scp -q "$1:/tmp/probe_$2.log" "$3" 2>/dev/null || : > "$3"
}
gpu_summary() {  # $1 probe file
  [ -s "$1" ] || { echo "no samples"; return; }
  # cpu ticks are summed from POSITIVE per-sample deltas, not first->last: the first H line is taken before
  # the engine starts and the last after it exits, so the counter is 0 at both ends and first->last printed
  # "0->0" for every leg (a summary that looks like the process never ran). cached_min ignores 0 for the
  # same reason -- Cached is read from /proc/meminfo on a node that briefly reports nothing.
  awk '
    $1=="G" { c=$6+0; if (c>0) { if (mn==""||c<mn) mn=c; if (mx==""||c>mx) mx=c }
              if ($3+0>pw) pw=$3+0; if ($4+0>tm) tm=$4+0; if ($5+0>um) um=$5+0 }
    $1=="H" { if (hv!="") { d=$3+0-hv; if (d>0) cpu+=d } hv=$3+0
              if (hsv!="") { db=$9+0-hsv; dt=$10+0-hst; if (db>0) sb+=db; if (dt>0) st+=dt } hsv=$9+0; hst=$10+0
              ck=$4+0; if (ck>0) { if (mi==""||ck<mi) mi=ck }
              if (t0=="") { t0=$2 } t1=$2 }
    END { printf "gpu pclk=%s..%sMHz util_max=%s%% pwr_max=%sW temp_max=%sC | engine cpu=%.1fs | node cpu=%.1f%% (%s..%s) cached_min=%sKB", mn, mx, um, pw, tm, cpu/100, (st>0? 100*sb/st : 0), t0, t1, mi }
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
    sampler_start "$TS_L" "${stamp}_L"; sampler_start "$TS_R" "${stamp}_R"
    P6_MOE_BATCH=$mb bash "$ROOT/scripts/hx_run.sh" pair "$NLAY" "$NSTEPS" "$stamp" > /tmp/abmb_${arm}_${i}.txt 2>&1
    sampler_stop "$TS_L" "${stamp}_L" "$d/gpu_lefty.csv"
    sampler_stop "$TS_R" "${stamp}_R" "$d/gpu_righty.csv"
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
