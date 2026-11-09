#!/bin/zsh
# Compares DEEPINFER_FAST_SAMPLING off and on in DSpark decoding, on prose and code, with the
# server's other speed defaults. sampling_ms is host time inside sampling per steady token.
cd ~/deepinfer-smoke
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 DEEPINFER_SMALL_BATCH=8 DEEPINFER_SPEC_BATCH=1
D=(--corpus corpus.txt --temperature 1 --max-tokens 400 --warmup 100 --spec)
ds() { n=$1; shift; ./run-smoke.sh dspark_speed.py $D "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -c Traceback logs/speed-$n.log) $(grep -h '"event": "result"' logs/speed-$n.log | sed -E 's/.*"tokens_per_round": ([0-9.]+).*"tokens_sha": "([0-9a-f]+)", "steady_tok_s": ([0-9.]+).*"ssd_wait_ms": ([0-9.]+), "sampling_ms": ([0-9.]+).*/sha=\2 steady=\3 ssd=\4 sampling=\5 per_round=\1/')"; }
for r in a b c; do
  for q in prose code; do
    DEEPINFER_FAST_SAMPLING= ds fs-off-$q-$r --question $q
    DEEPINFER_FAST_SAMPLING=1 ds fs-on-$q-$r --question $q
  done
done
echo ALLDONE
