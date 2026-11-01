#!/bin/zsh
# Scores our build against fresh Fireworks answers, with 4-bit and original 8-bit Engram.
cd ~/deepinfer-smoke
S=$HOME/models/dsv41-stage/shards
E=(--engram-fp8 $S/model-00047-of-00048.safetensors $S/model-00048-of-00048.safetensors)
run() { n=$1; shift; echo "=== $n $(date +%T)"; ./run-smoke.sh score_official.py "$@" 2>&1 | tee logs/score-$n.log | grep -E 'summary|skip|Traceback|Error' | cut -c1-300; }
run fw1017-general-eg4 --set quality/fw/fw1017-general
run fw1017-general-eg8 --set quality/fw/fw1017-general $E
run fwold-general-eg4 --set quality/fw/fwold-general
run fw1017-long-eg4 --set quality/fw/fw1017-long
run fw1017-long-eg8 --set quality/fw/fw1017-long $E
sysctl -n vm.swapusage
echo ALLDONE
