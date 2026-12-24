#!/bin/zsh
# Keeps `market-maker record` running on Savi's Mac under the shared guard (BENCH-PROTOCOL.md).
#
#   scripts/record-supervisor.sh [record options...]      # e.g. --days 35
#
# - guarded gates the start on machine load and disk. GUARDED_SERVER=1 marks the recorder as a
#   live data recorder (BENCH-PROTOCOL.md, "Live data recorders", 2026-12-24): another
#   session's HARD timing lock does not stop it, because a gap in the feed cannot be recorded
#   again. Before that date a HARD lock stopped it and this loop started it again.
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
  GUARDED_SERVER=1 ${=guard} caffeinate -s uv run --project $here --frozen market-maker record --dir $dir "$@" >> $dir/recorder.log 2>&1
  rc=$?
  print "$(date -u +%FT%TZ) recorder exited rc=$rc" >> $dir/recorder.log
  (( rc == 0 || rc == 2 )) && break
  sleep 60
done
