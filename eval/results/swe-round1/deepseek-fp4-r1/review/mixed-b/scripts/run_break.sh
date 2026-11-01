#!/bin/bash
# run_break.sh <id> <script>: run a break script on base, patch and gold.
id=$1; sc=$2
for m in base patch gold; do
  echo "=== $id $m"
  bash /tmp/rvB-work/scripts/vmrun.sh $id $m "PYTHONPATH=/testbed python -W ignore /rv/scripts/$sc 2>&1 | tail -80"
done
