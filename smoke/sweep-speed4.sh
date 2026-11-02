#!/bin/zsh
# Waits for sweep-speed3, then tests more threads for speculative reads, in fresh processes.
cd ~/deepinfer-smoke
while ! grep -q ALLDONE logs/sweep-speed3.log; do sleep 30; done
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1
P=(--corpus corpus.txt --cache-gb 90 --tokens 300 --warmup 100 --replay 20)
pd() { n=$1; shift; ./run-smoke.sh profile_decode.py $P "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -E '"label": "decode"' logs/speed-$n.log | sed -E 's/.*"tok_s": ([0-9.]+).*"ssd_wait_ms": ([0-9.]+), "misses": ([0-9.]+).*"spec_hits": ([0-9.]+).*"spec_GB_token": ([0-9.]+), "read_GB_s": ([0-9.]+).*/tok_s=\1 ssd=\2 miss=\3 spec=\4 specGB=\5 GBs=\6/')$(grep -E 'Traceback' logs/speed-$n.log)"; }
for r in a b; do
  pd st-k3t1-$r --spec-k 3 --spec-threads 1
  pd st-k3t2-$r --spec-k 3 --spec-threads 2
  pd st-k3t4-$r --spec-k 3 --spec-threads 4
  pd st-k4t4-$r --spec-k 4 --spec-threads 4
  pd st-k6t4-$r --spec-k 6 --spec-threads 4
  pd st-k6t8-$r --spec-k 6 --spec-threads 8
done
echo ALLDONE
