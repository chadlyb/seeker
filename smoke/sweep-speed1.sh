#!/bin/zsh
# Tests the speed ideas one at a time, in fresh processes, against the one-kernel Sinkhorn baseline.
cd ~/deepinfer-smoke
export DEEPINFER_HC_KERNEL=1
P=(--corpus corpus.txt --cache-gb 90 --tokens 300 --warmup 100 --replay 20)
C=(--corpus corpus.txt --cache-gb 90 --prompt-tokens 8000 --native-only)
pd() { n=$1; shift; "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -E '"label": "(decode|replay-compute)"' logs/speed-$n.log | sed -E 's/.*"label": "([a-z-]+)".*"tok_s": ([0-9.]+).*"ssd_wait_ms": ([0-9.]+), "misses": ([0-9.]+).*"spec_hits": ([0-9.]+).*"read_GB_s": ([0-9.]+).*/\1 tok_s=\2 ssd=\3 miss=\4 spec=\5 GBs=\6/' | tr '\n' ' ')$(grep -E 'Traceback' logs/speed-$n.log)"; }
pc() { n=$1; shift; "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -E '"event": "(native|logits_sha)"' logs/speed-$n.log | tail -n 2 | sed -E 's/.*"sha": "([0-9a-f]+)".*/sha=\1/; s/.*"ms_token": ([0-9.]+).*"sync_wait_ms": ([0-9.]+), "host_ms": ([0-9.]+).*"syncs_per_token": (\{[^}]*\}).*/ms=\1 wait=\2 host=\3 \4/' | tr '\n' ' ')$(grep -E 'Traceback' logs/speed-$n.log)"; }
for r in a b; do
  pd base-$r ./run-smoke.sh profile_decode.py $P
  DEEPINFER_IO_SPLIT=2 pd io2-$r ./run-smoke.sh profile_decode.py $P
  DEEPINFER_IO_SPLIT=4 pd io4-$r ./run-smoke.sh profile_decode.py $P
  pd spec6-$r ./run-smoke.sh profile_decode.py $P --spec-k 6
  MLX_MAX_OPS_PER_BUFFER=10 pd ops10-$r ./run-smoke.sh profile_decode.py $P
  MLX_MAX_OPS_PER_BUFFER=20 pd ops20-$r ./run-smoke.sh profile_decode.py $P
  DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 pd e1e2-$r ./run-smoke.sh profile_decode.py $P
done
pc c-base ./run-smoke.sh profile_compute.py $C
DEEPINFER_NO_INDEX_EVAL=1 pc c-e2 ./run-smoke.sh profile_compute.py $C
DEEPINFER_ASYNC_EXPERTS=1 pc c-e1 ./run-smoke.sh profile_compute.py $C
DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 pc c-e1e2 ./run-smoke.sh profile_compute.py $C
echo ALLDONE
