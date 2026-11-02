#!/bin/zsh
# Measures the one-kernel Sinkhorn's spread under one ULP of noise, to compare with sweep-noise.sh.
cd ~/deepinfer-smoke
for s in 1 2 3; do
  DEEPINFER_HC_KERNEL=1 DEEPINFER_HC_NOISE=$s ./run-smoke.sh score_official.py --set quality/fw/fw1017-long > logs/score-fw1017-long-hckernel-noise$s.log 2>&1
  tail -n 1 logs/score-fw1017-long-hckernel-noise$s.log | cut -c1-200
done
echo ALLDONE
