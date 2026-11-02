#!/bin/zsh
# Runs each compute profile in a fresh process, one at a time, on the Mac.
cd ~/deepinfer-smoke
run() { n=$1; shift; echo "=== $n $(date +%T)"; "$@" > logs/profile-compute-$n.log 2>&1; grep -E '"event": "(native|forced|summary|sinkhorn_parity)"|Traceback|Error' logs/profile-compute-$n.log | tail -n 8 | cut -c1-230; }
A=(--corpus corpus.txt --cache-gb 90)
run kernel ./run-smoke.sh profile_compute.py $A --prompt-tokens 8000 --sinkhorn-kernel --native-only
run base32k ./run-smoke.sh profile_compute.py $A --prompt-tokens 32000
MLX_MAX_OPS_PER_BUFFER=1000 run ops1000 ./run-smoke.sh profile_compute.py $A --prompt-tokens 8000 --native-only
MLX_MAX_OPS_PER_BUFFER=20 run ops20 ./run-smoke.sh profile_compute.py $A --prompt-tokens 8000 --native-only
MLX_MAX_MB_PER_BUFFER=4096 run mb4096 ./run-smoke.sh profile_compute.py $A --prompt-tokens 8000 --native-only
MLX_METAL_FAST_SYNCH=1 run fastsync ./run-smoke.sh profile_compute.py $A --prompt-tokens 8000 --native-only
echo ALLDONE
