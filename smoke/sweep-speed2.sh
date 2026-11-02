#!/bin/zsh
# Waits for sweep-speed1, then tests small-batch forwards and collects predictor data.
cd ~/deepinfer-smoke
while ! grep -q ALLDONE logs/sweep-speed1.log; do sleep 30; done
export DEEPINFER_HC_KERNEL=1
./run-smoke.sh dspark_speed.py --corpus corpus.txt --max-tokens 130 --warmup 10 --tokens-out /tmp/ds-tokens.json > logs/speed-tokens.log 2>&1
tail -n 1 logs/speed-tokens.log | cut -c1-160
run() { n=$1; shift; "$@" > logs/speed-$n.log 2>&1; echo "=== $n"; grep -E '"event": "(single|batch)"|Traceback|Error' logs/speed-$n.log | cut -c1-190; }
run batch-base ./run-smoke.sh batch_vs_single.py --corpus corpus.txt --tokens-in /tmp/ds-tokens.json
DEEPINFER_SMALL_BATCH=8 run batch-small ./run-smoke.sh batch_vs_single.py --corpus corpus.txt --tokens-in /tmp/ds-tokens.json
./run-smoke.sh predictor_data.py --trajectory traj-dagrun.json --out /tmp/ds-pred --max-decode 12000 > logs/predictor-data.log 2>&1
tail -n 1 logs/predictor-data.log | cut -c1-160
~/vllm-metal/venv/bin/python -I -B fit_predictor.py /tmp/ds-pred > logs/fit-predictor.log 2>&1
grep -E 'predictor|Traceback|Error' logs/fit-predictor.log | cut -c1-200
echo ALLDONE
