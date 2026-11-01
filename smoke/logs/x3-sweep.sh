#!/bin/zsh
# Scores and times the build with 3-bit experts in the 14 lowest layers.
cd ~/deepinfer-smoke
export DSSMOKE_MODEL=$HOME/models/dsv41-x3
run() { n=$1; shift; echo "=== $n $(date +%T)"; ./run-smoke.sh score_official.py "$@" 2>&1 | tee logs/score-$n.log | grep -E 'summary|skip|Traceback|Error' | cut -c1-300; }
run fw1017-general-x3 --set quality/fw/fw1017-general
run fw1017-long-x3 --set quality/fw/fw1017-long
echo "=== speed $(date +%T)"
./run-smoke.sh dspark_speed.py --corpus corpus.txt 2>&1 | tee logs/dspark-plain-t0-x3.log | grep -E '"result"|Traceback|Error' | cut -c1-520
./run-smoke.sh dspark_speed.py --corpus corpus.txt --temperature 1 2>&1 | tee logs/dspark-plain-t1-x3.log | grep -E '"result"|Traceback|Error' | cut -c1-520
sysctl -n vm.swapusage
echo ALLDONE
