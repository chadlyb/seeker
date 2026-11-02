#!/bin/zsh
# Compares the one-kernel Sinkhorn with the op-by-op version, in fresh processes, one at a time.
cd ~/deepinfer-smoke
run() { n=$1; shift; echo "=== $n $(date +%T)"; "$@" > logs/$n.log 2>&1; grep -E '"event": "(phase|end)"|^(NLL|mean|short|Traceback)|Error' logs/$n.log | tail -n 5 | cut -c1-240; tail -n 3 logs/$n.log | cut -c1-200; }
P=(--corpus corpus.txt --cache-gb 90 --tokens 300 --warmup 100 --replay 20)
run profile-hc-base-a ./run-smoke.sh profile_decode.py $P
DEEPINFER_HC_KERNEL=1 run profile-hc-kernel-a ./run-smoke.sh profile_decode.py $P
run profile-hc-base-b ./run-smoke.sh profile_decode.py $P
DEEPINFER_HC_KERNEL=1 run profile-hc-kernel-b ./run-smoke.sh profile_decode.py $P
DEEPINFER_HC_KERNEL=1 run score-fw1017-general-hckernel ./run-smoke.sh score_official.py --set quality/fw/fw1017-general
DEEPINFER_HC_KERNEL=1 run score-fw1017-long-hckernel ./run-smoke.sh score_official.py --set quality/fw/fw1017-long
echo ALLDONE
