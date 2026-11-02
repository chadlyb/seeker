#!/bin/zsh
# Waits for the kernel sweep, then traces routing for two real agent sessions, one at a time.
cd ~/deepinfer-smoke
while ! grep -q ALLDONE logs/sweep-kernel.log; do sleep 30; done
mkdir -p /tmp/ds-traces
for t in tagrle-codec dagrun; do
  echo "=== $t $(date +%T)"
  ./run-smoke.sh trace_routes.py --trajectory traj-$t.json --out /tmp/ds-traces/$t.jsonl > logs/trace-$t.log 2>&1
  tail -n 1 logs/trace-$t.log | cut -c1-220
done
echo ALLDONE
