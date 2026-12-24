#!/bin/zsh
# Keeps `market-maker record` running on Savi's Mac under the shared guard (BENCH-PROTOCOL.md).
#
#   scripts/record-supervisor.sh [record options...]      # e.g. --days 35
#
# - guarded waits while another session holds a HARD timing lock and stops the recorder when
#   one appears (the recorder closes its file and logs the span); this loop then starts it again.
# - caffeinate -s keeps the Mac from idle-sleeping, on AC power only. The recorder itself
#   pauses on battery, with the lid closed, under 20 GiB free disk, or at the 15 GB store cap.
# - Clean stop: kill -TERM "$(cat ~/Projects/.mm-data/recorder.pid)". The recorder exits 0
#   and this loop ends.
# Raw data stays in $MM_DATA (default ~/Projects/.mm-data), outside every git repository.
set -u
setopt NO_BG_NICE
dir=${MM_DATA:-$HOME/Projects/.mm-data}
here=${0:A:h:h}
guard=${MM_GUARD-$HOME/Projects/bin/guarded}
mkdir -p $dir
while true; do
  ${=guard} caffeinate -s uv run --project $here --frozen market-maker record --dir $dir "$@" >> $dir/recorder.log 2>&1
  rc=$?
  print "$(date -u +%FT%TZ) recorder exited rc=$rc" >> $dir/recorder.log
  (( rc == 0 || rc == 2 )) && break
  sleep 60
done
