#!/usr/bin/env bash
# hx_run.sh -- take the pair lock (Rick's standing override) and run one tp_pair.sh job.
#
# Two agents share this repo, so tp_pair.sh's lock is usually held by the other session's run. Its
# cleanup_ranks() kills every glm_serve by PID on BOTH nodes, so a second job overlapping the first
# destroys both measurements. The override is: stop the holder by PID, wait for the lock, then run.
#
# NEVER pkill/pgrep -f on a pattern here: the shell running the kill matches its own command line and
# SIGTERMs itself (exit 143 mid-call, which reads like a mysterious failure).
#
# Usage: scripts/hx_run.sh <mode> <nlay> <nsteps> <stamp>   (env is passed through from the caller)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOCK=/tmp/vybforge_tppair.lock

for attempt in 1 2 3; do
  if flock -n -E 99 "$LOCK" -c true 2>/dev/null; then break; fi
  holders=$(fuser "$LOCK" 2>/dev/null | tr -s ' ' '\n')
  if [ -z "$holders" ]; then sleep 2; continue; fi
  for p in $holders; do
    cmd=$(ps -o cmd= -p "$p" 2>/dev/null | cut -c1-60)
    echo "hx_run: stopping lock holder pid=$p ($cmd)"
    kill -TERM "$p" 2>/dev/null
  done
  sleep 6
done
if ! flock -n -E 99 "$LOCK" -c true 2>/dev/null; then
  echo "hx_run: could not take $LOCK after 3 attempts"; exit 3
fi

echo "hx_run: lock free, launching tp_pair.sh $*"
exec bash "$ROOT/scripts/tp_pair.sh" "$@"
