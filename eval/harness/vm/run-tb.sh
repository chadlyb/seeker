#!/bin/sh
# Run Harbor's Terminus-2 agent on Terminal-Bench 2.1 tasks against the model llama-server is serving.
#
#   run-tb.sh <model-alias> <run-name> <context> <max_output_tokens> <temperature> <agent-timeout-multiplier> <task> [<task> ...]
#
# Tasks come from the pinned, verified local copy of the dataset, or from TASKS=<dir> if set (e.g. the
# custom Go run copies, ~/eval/custom-tasks-run/go). Results go to ~/eval/runs/tb/<run-name>/; tasks that
# already have a job folder there are skipped, so a stopped run can be restarted with the same command.
# Terminal recording is off: it would install asciinema in the container, which has no network.
# The API key is passed as OPENAI_API_KEY to the Harbor process only; Terminus-2 calls the model from
# the VM and only sends shell commands into the task container, so the key never enters a container.
set -eu
MODEL=$1; RUN=$2; CTX=$3; MAXOUT=$4; TEMP=$5; MULT=$6; shift 6
TASKS=${TASKS:-$HOME/eval/data/tb21-3e235dff6880/tasks}
OUT=$HOME/eval/runs/tb/$RUN
mkdir -p "$OUT"
INFO="{\"max_input_tokens\": $CTX, \"max_output_tokens\": $MAXOUT, \"input_cost_per_token\": 0, \"output_cost_per_token\": 0}"

for t in "$@"; do
    if [ -e "$OUT/$t" ]; then echo "=== $t: already run, skipped" | tee -a "$OUT/console.log"; continue; fi
    echo "=== $t" | tee -a "$OUT/console.log"
    OPENAI_API_KEY=$(cat "$HOME/.config/llama/api-key") \
      "$HOME/.local/bin/harbor" run -p "$TASKS/$t" -a terminus-2 -m "openai/$MODEL" \
        --ak "api_base=http://192.168.0.169:8080/v1" --ak "temperature=$TEMP" --ak "model_info=$INFO" --ak "record_terminal_session=false" \
        -n 1 --agent-timeout-multiplier "$MULT" --jobs-dir "$OUT" --job-name "$t" -q 2>&1 | tee -a "$OUT/console.log"
done
