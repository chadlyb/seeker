#!/bin/bash
# Runs on the PC (Git Bash). The overnight queue of 2026-11-02, in order:
#   1. sweep-speed7.sh on the Mac: expert guesses during speculative batches, three repeats.
#   2. custom-deepseek-spec-r2: the five Go tasks with the server defaults (DSpark and speed patches on).
#   3. custom-deepseek-nodspark-r1: the same tasks with DSpark off and the patches on.
#   4. custom-deepseek-spec-hard-r1: logkv-store and stencil-bugfix with the defaults.
# The relay and the SSH tunnel must already be running. The server restarts cold before each Go run.
set -u
mac() { ssh -n -o ClearAllForwardings=yes -o ConnectTimeout=30 "${DS_HOST:-mac}" "$@"; }
vm() { ssh -n -o ClearAllForwardings=yes -o ConnectTimeout=30 linuxvm-agent "$@"; }
say() { echo "$(date '+%H:%M:%S') $*"; }
FIVE="rowql dagrun tagrle-codec logtally-cli agenda-bugfix"

stop_server() {
    mac 'P=$(pgrep -f "[d]sserve.py"); [ -n "$P" ] && kill $P; sleep 5; pgrep -f "[d]sserve.py" && echo still-running || true'
}

start_server() {  # $1 = log name, $2 = environment prefix
    stop_server
    mac "cd ~/deepinfer-smoke; $2 nohup ./run-server.sh --cache-gb 90 --max-prompt-tokens 147456 > logs/server-$1.log 2>&1 < /dev/null & echo started"
    for _ in $(seq 60); do
        if mac "grep -q '\"event\": \"loaded\"' ~/deepinfer-smoke/logs/server-$1.log"; then
            say "server $1: $(mac "grep '\"event\": \"loaded\"' ~/deepinfer-smoke/logs/server-$1.log")"
            return 0
        fi
        sleep 10
    done
    say "server $1 failed to load"; mac "tail -5 ~/deepinfer-smoke/logs/server-$1.log"; return 1
}

run_tasks() {  # $1 = run name, rest = tasks
    run=$1; shift
    vm "mkdir -p ~/eval/runs/tb; TASKS=\$HOME/eval/custom-tasks-run/go nohup ~/eval/bin/run-tb.sh deepseek-flash-mac $run 131072 16384 1.0 2 $* > ~/eval/runs/tb/$run.nohup.log 2>&1 < /dev/null & echo started"
    sleep 30
    while vm "pgrep -f '[b]in/run-tb.sh deepseek-flash-mac $run' > /dev/null"; do sleep 120; done
    say "run $run finished"
    vm "python3 -I ~/eval/bin/tb-table.py ~/eval/runs/tb/$run"
    mac 'sysctl vm.swapusage'
}

say "1. sweep-speed7"
stop_server
mac 'cd ~/deepinfer-smoke; ./sweep-speed7.sh > logs/sweep-speed7.log 2>&1 < /dev/null'
mac 'cat ~/deepinfer-smoke/logs/sweep-speed7.log'

say "2. custom-deepseek-spec-r2"
start_server eval-spec-r2 "" && run_tasks custom-deepseek-spec-r2 $FIVE

say "3. custom-deepseek-nodspark-r1"
start_server eval-nodspark-r1 "DEEPINFER_ENABLE_MTP_VARLEN=" && run_tasks custom-deepseek-nodspark-r1 $FIVE

say "4. custom-deepseek-spec-hard-r1"
start_server eval-spec-hard-r1 "" && run_tasks custom-deepseek-spec-hard-r1 logkv-store stencil-bugfix

stop_server
say "ALLDONE"
