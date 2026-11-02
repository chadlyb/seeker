#!/bin/zsh
# Waits for the traces, then measures how far long-prompt scores move under one ULP of hc noise.
cd ~/deepinfer-smoke
while ! grep -q ALLDONE logs/sweep-trace.log; do sleep 30; done
for s in 1 2 3; do
  DEEPINFER_HC_NOISE=$s ./run-smoke.sh score_official.py --set quality/fw/fw1017-long > logs/score-fw1017-long-hcnoise$s.log 2>&1
  tail -n 1 logs/score-fw1017-long-hcnoise$s.log | cut -c1-200
done
echo ALLDONE
