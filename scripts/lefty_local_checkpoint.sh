#!/usr/bin/env bash
# lefty_local_checkpoint.sh -- get the 164 GB GLM-5.3 checkpoint onto lefty's OWN NVMe.
#
# Why: lefty has been reading it from /mnt/apex, which is apex's /usr/export over Wi-Fi NFS at a
# measured 38.9 MB/s (dd iflag=direct, 512 MiB), while righty's local copy reads at 2.8 GB/s on the
# same test -- 72x. Nothing ever chose NFS for the weights; that is just where the download landed.
#
# Source: RIGHTY's local copy over the RoCE rail (192.168.192.2) rather than apex over Wi-Fi. The
# ssh alias supplies user/identity; -o HostName overrides only the address, so ~/.ssh/config's
# IdentityFile still applies (raw IPs bypass it and produce intermittent 255s).
set -u
SRC=righty
DST=/srv/models/glm53-checkpoint
LOG=/tmp/modelcopy_lefty.log
mkdir -p "$DST"

echo "START $(date -Is)" > "$LOG"
df -h / | tail -1 >> "$LOG"
rsync -a --delete-after -e "ssh -o HostName=192.168.192.2 -o BatchMode=yes" \
      "$SRC:$DST/" "$DST/" >> "$LOG" 2>&1
rc=$?
echo "RSYNC_EXIT=$rc $(date -Is)" >> "$LOG"
du -sh "$DST" >> "$LOG"
ls "$DST"/model-*-of-00083.safetensors 2>/dev/null | wc -l >> "$LOG"
df -h / | tail -1 >> "$LOG"
