#!/bin/zsh
# Waits for sweep-speed4, then scores batched verification on the small-batch path against the provider's answers.
cd ~/deepinfer-smoke
while ! grep -q ALLDONE logs/sweep-speed4.log; do sleep 30; done
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 DEEPINFER_SMALL_BATCH=8
sc() { n=$1; shift; "$@" > logs/score-$n.log 2>&1; echo "$n $(grep '"event": "summary"' logs/score-$n.log | tail -n 1 | cut -c1-210) tb=$(grep -c Traceback logs/score-$n.log)"; }
sc fw1017-general-small4 ./run-smoke.sh score_official.py --set quality/fw/fw1017-general --batch 4
sc fw1017-long-small4 ./run-smoke.sh score_official.py --set quality/fw/fw1017-long --batch 4
for s in 1 2 3; do DEEPINFER_HC_NOISE=$s sc fw1017-long-small4-noise$s ./run-smoke.sh score_official.py --set quality/fw/fw1017-long --batch 4; done
echo ALLDONE
