#!/usr/bin/env bash
# node_probe.sh -- one line per second: GPU state (G) and host state (H), for slow-mode diagnosis.
#
#   G <HH:MM:SS> <pwr W> <gtemp C> <sm %> <sm_clk MHz> <fb MiB>
#   H <HH:MM:SS> <cpu_ticks> <cached_kb> <dirty_kb> <pgmajfault> <disk_read_sect> <nproc>
#
# WHY both halves on one timeline: the pair's slow mode is a uniform 20-35% inflation of BOTH the attention
# and FFN windows with identical GPU clocks (2,405-2,509 MHz in fast and slow legs alike) and identical
# read-path time (GXREAD readMs 69.3 vs 70.2 s across a 9.3 s and a 12.5 s leg). Equal GPU clocks with a
# uniformly slower layer body leaves host CPU or DRAM bandwidth as the candidate, and neither can be
# recovered after the run -- so they are sampled while it runs.
#
# cpu_ticks is utime+stime summed over the glm_serve processes, in USER_HZ (usually 100/s). Compare it to
# the leg's wall time: same ticks with longer wall = the process was descheduled or waiting; more ticks for
# the same work = more instructions executed (slower memory, different code path).
set -u
while :; do
  ts=$(date +%H:%M:%S)
  g=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,clocks.sm,memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' | tr ',' ' ')
  cpu=0; np=0
  for p in $(pgrep -f 'glm_serve\.vyb' 2>/dev/null); do
    [ -r "/proc/$p/stat" ] || continue
    t=$(awk '{print $14 + $15}' "/proc/$p/stat" 2>/dev/null)
    [ -n "${t:-}" ] || continue
    cpu=$((cpu + t)); np=$((np + 1))
  done
  cached=$(awk '/^Cached:/{print $2}' /proc/meminfo 2>/dev/null)
  dirty=$(awk '/^Dirty:/{print $2}' /proc/meminfo 2>/dev/null)
  maj=$(awk '/^pgmajfault /{print $2}' /proc/vmstat 2>/dev/null)
  # SYSTEM CPU, not just the engine's. The second slow mode inflates the whole FFN host path by 20-40% with
  # peak GPU utilisation at 29% (96% on healthy legs), which is what a competing process on the node looks
  # like. glm_serve utime+stime cannot see that; /proc/stat can, so record the aggregate busy and total
  # ticks and let the analysis take the difference.
  set -- $(awk '/^cpu /{busy=$2+$3+$4+$7+$8; tot=busy+$5+$6; print busy, tot}' /proc/stat 2>/dev/null)
  sbusy=${1:-0}; stot=${2:-0}
  dev=$(findmnt -no SOURCE /srv/models 2>/dev/null | sed 's|/dev/||')
  rd=0
  if [ -n "${dev:-}" ]; then rd=$(awk -v d="$dev" '$3==d {print $6}' /proc/diskstats 2>/dev/null); fi
  echo "G $ts ${g:-none}"
  echo "H $ts $cpu ${cached:-0} ${dirty:-0} ${maj:-0} ${rd:-0} $np ${sbusy:-0} ${stot:-0}"
  sleep 1
done
