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
  # dmon at 1 s, not a 2 s nvidia-smi poll: a leg spends ~50-60 s in staging/fill and ~1 s per compute step,
  # so a 2 s poll reports idle clocks and <10 W for the whole leg and cannot see the step at all. -s pucm =
  # power, utilisation, clocks, memory; the header is repeated once at start (first line is '#'), so summary
  # code must skip it.
  ssh -o ConnectTimeout=8 -o IdentitiesOnly=yes "$1" \
    'nvidia-smi dmon -s pucm -d 1 -c 900 -o T' > "$2" 2>/dev/null
}
gpu_summary() {  # $1 dmon file (with -o T)
  # dmon -s pucm -o T column layout, measured on this fleet: 1=HH:MM:SS 2=gpu 3=pwr(W) 4=gtemp(C)
  # 5=mtemp 6=sm(%) 7=mem(%) 8..11=enc/dec/jpg/ofa 12=mclk 13=pclk 14=fb(MB). mclk reports '-' on GB10, so
  # the SM clock is column 13. Header lines start with '#' and are skipped.
  [ -s "$1" ] || { echo "no samples"; return; }
  awk '$1!~/^#/ && $2~/^[0-9]+$/ {clk=$13; if(clk!="" && clk!="-"){if(mn==""||clk<mn)mn=clk; if(mx==""||clk>mx)mx=clk}
                    if($3!=""){if(pw==""||$3>pw)pw=$3}
                    if($4!=""){if(tm==""||$4>tm)tm=$4}
                    if($6!=""){if(um==""||$6>um)um=$6}
                    if($14!="-" && $14!=""){if(fb==""||$14>fb)fb=$14}
                    n++}
              END{printf "pclk_min=%s pclk_max=%s power_max=%sW temp_max=%sC sm_util_max=%s%% fb_max=%sMB samples=%d", mn, mx, pw, tm, um, fb, n}' "$1"
}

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
