#!/usr/bin/env bash
# Runs on the PC, from Git Bash. Applies the benchmark's context rule without a person watching:
# when a request reaches 120K total tokens, end the running task with the VM's end-task.sh.
# queue-swe20.sh in the VM then moves on to the next task. See local-llm-eval/eval/HANDOFF.md.
#
#   context-watch.sh <relay log> <run name>
set -uo pipefail

log=$1
run=$2
limit=120000

tail -n0 -F "$log" 2>/dev/null | while read -r line; do
    line=${line%$'\r'} # Tee-Object writes CRLF
    case "$line" in
    *"usage prompt="*) ;;
    *) continue ;;
    esac
    total=${line##*total=}
    case "$total" in
    '' | *[!0-9]*) continue ;;
    esac
    [ "$total" -ge "$limit" ] || continue

    id=$(ssh -n linuxvm-agent "grep ' start ' ~/eval/runs/swe/$run.progress | tail -1 | cut -d' ' -f4")
    case "$id" in
    '' | *[!a-zA-Z0-9_-]*)
        echo "$(date '+%F %T') $total tokens, but no valid task id: '$id'"
        continue
        ;;
    esac
    echo "$(date '+%F %T') $id reached $total tokens; ending it"
    ssh -n linuxvm-agent "~/eval/bin/end-task.sh $run $id 'context rule: $total tokens at the 120K line'"
    sleep 30 # a late reply from the ended task must not end the next one
done
