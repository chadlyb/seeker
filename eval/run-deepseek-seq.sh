#!/bin/sh
# Runs SWE tasks one at a time, in the order given, so easy tasks finish before hard ones.
# Usage: run-deepseek-seq.sh <run> <instance-id>...
R=$1; shift
D=$HOME/eval/runs/swe/$R
for id in "$@"; do
    echo "$(date '+%F %T') start $id" >> "$D.progress"
    "$HOME/eval/bin/run-swe.sh" deepseek-flash-mac "$R" "^$id\$" 16384 1.0
    echo "$(date '+%F %T') end $id rc=$?" >> "$D.progress"
    cp "$D/console.log" "$D/console-$id.log" 2>/dev/null
done
echo "$(date '+%F %T') ALLDONE" >> "$D.progress"
