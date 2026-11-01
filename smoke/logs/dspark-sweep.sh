#!/bin/zsh
# DSpark against plain decoding at a 90 GiB cache, one fresh process per configuration.
cd ~/deepinfer-smoke
run() { n=$1; shift; echo "=== $n $(date +%T)"; ./run-smoke.sh dspark_speed.py --corpus corpus.txt --tokens-out /tmp/ds-$n.json "$@" 2>&1 | tee logs/dspark-$n.log | grep -E '"event": "result"|Traceback|Error' | cut -c1-560; }
run plain-t0 
run spec-t0 --spec
cmp /tmp/ds-plain-t0.json /tmp/ds-spec-t0.json && echo GREEDY-MATCH || echo GREEDY-DIFFERS
run plain-t1 --temperature 1
run spec-t1 --spec --temperature 1
run spec-t1-adaptive --spec --adaptive --temperature 1
run spec-t1-thr02 --spec --temperature 1 --threshold 0.2
run spec-t1-thr08 --spec --temperature 1 --threshold 0.8
run plain-t1-code --temperature 1 --question code
run spec-t1-code --spec --temperature 1 --question code
sysctl -n vm.swapusage
echo ALLDONE
