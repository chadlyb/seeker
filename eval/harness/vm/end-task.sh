#!/bin/sh
# End one SWE task early under the "context exhausted" rule (see RESULTS-CODING.md): stop the runner and the
# task's container, record an empty patch (scored as unresolved), and drop entries the runner recorded for
# tasks it never started. Resume afterwards with the same run-swe.sh command; finished tasks are skipped.
#
#   end-task.sh <run-name> <instance-id> "<reason>"
set -eu
RUN=$1; IID=$2; REASON=$3
OUT=$HOME/eval/runs/swe/$RUN
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock

# brackets keep pkill from matching this script's own command line
pkill -INT -f "[m]ini-extra swebench" || true; sleep 5
pkill -TERM -f "[m]ini-extra swebench" || true; pkill -TERM -f "[r]un-swe.sh" || true; sleep 2
for c in $(docker ps -q --filter name=minisweagent-); do docker container stop -t 1 "$c" >/dev/null; done

stamp=$(date +%Y%m%d-%H%M%S)
cp "$OUT/preds.json" "$OUT/preds.json.bak-$stamp"
cp "$OUT/console.log" "$OUT/console-$stamp.log"
python3 -I - "$OUT/preds.json" "$IID" <<'EOF'
import json, sys
path, iid = sys.argv[1], sys.argv[2]
p = json.load(open(path))
model = next((v["model_name_or_path"] for v in p.values()), "")
p[iid] = {"model_name_or_path": model, "instance_id": iid, "model_patch": ""}
for k in [k for k, v in p.items() if v["model_patch"] is None]:
    p.pop(k); print("removed never-run entry:", k)
json.dump(p, open(path, "w"), indent=4)
print(f"{iid}: recorded as an empty patch; {len(p)} entries")
EOF
echo "$IID: $REASON ($(date -I))" >> "$OUT/MANUAL-NOTES.txt"
ps -eo pid,args | grep -E "[m]ini-extra|[r]un-swe" || echo "runner stopped"
