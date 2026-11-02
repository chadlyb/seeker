#!/bin/zsh
# Repeats the test of expert guesses during speculative batches (DEEPINFER_SPEC_BATCH), on prose and code.
cd ~/deepinfer-smoke
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 DEEPINFER_SMALL_BATCH=8
D=(--corpus corpus.txt --temperature 1 --max-tokens 400 --warmup 100 --spec)
ds() { n=$1; shift; ./run-smoke.sh dspark_speed.py $D "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -c Traceback logs/speed-$n.log) $(grep -h '"event": "result"' logs/speed-$n.log | sed -E 's/.*"tokens_sha": "([0-9a-f]+)", "steady_tok_s": ([0-9.]+).*"ssd_wait_ms": ([0-9.]+).*/sha=\1 steady=\2 ssd=\3/')"; }
for r in a b c; do
  for q in prose code; do
    ds sb-none-$q-$r --question $q
    DEEPINFER_SPEC_BATCH=1 ds sb-h1-$q-$r --question $q
  done
done
echo ALLDONE
