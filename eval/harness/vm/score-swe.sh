#!/bin/sh
# Score a mini-swe-agent run with the swebench harness, using the approved newer dataset revision
# (SWE-bench/SWE-bench_Verified @ 78f471bf…, see PINS.md). Images must already be pulled (pull-approved.sh).
#
#   score-swe.sh <run-name> [workers]          # run in ~/eval/runs/swe/<run-name>/
set -eu
RUN=$1; WORKERS=${2:-2}
N=$HOME/eval/data/swe-bench-verified-new-78f471bf655a3137b2e8a75af1501690ec009ec3
D=$HOME/eval/runs/swe/$RUN
IDS=$(python3 -c "import json; print(' '.join(json.load(open('$D/preds.json'))))")
mkdir -p "$D/eval"; cd "$D/eval"
"$HOME/.local/bin/swebench-python" -m swebench.harness.run_evaluation \
    --dataset_name "$N/verified.jsonl" --predictions_path ../preds.json \
    --instance_ids $IDS --max_workers "$WORKERS" --run_id "$RUN" --report_dir . 2>&1 |
    grep -E "^Instances (submitted|completed|resolved|unresolved|with empty|with errors|with likely)"
python3 - <<EOF
import glob, json
j = json.load(open(glob.glob("*.$RUN.json")[0]))
print("resolved:", sorted(j["resolved_ids"]))
print("unresolved:", sorted(j["unresolved_ids"]))
EOF
