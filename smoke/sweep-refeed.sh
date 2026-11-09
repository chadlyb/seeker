#!/bin/zsh
# Compares DEEPINFER_NO_REFEED off and on in DSpark decoding, on prose and code, with the server's
# other speed defaults.
cd ~/deepinfer-smoke
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 DEEPINFER_SMALL_BATCH=8 DEEPINFER_SPEC_BATCH=1 DEEPINFER_FAST_SAMPLING=1
D=(--corpus corpus.txt --temperature 1 --max-tokens 400 --warmup 100 --spec)
ds() { n=$1; shift; ./run-smoke.sh dspark_speed.py $D "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -c Traceback logs/speed-$n.log) $(grep -h '"event": "result"' logs/speed-$n.log | sed -E 's/.*"rounds": ([0-9]+), "drafted": ([0-9]+), "accepted": ([0-9]+).*"tokens_per_round": ([0-9.]+).*"tokens_sha": "([0-9a-f]+)", "steady_tok_s": ([0-9.]+).*"ssd_wait_ms": ([0-9.]+).*/sha=\5 steady=\6 ssd=\7 rounds=\1 drafted=\2 accepted=\3 per_round=\4/')"; }
for r in a b c; do
  for q in prose code; do
    DEEPINFER_NO_REFEED= ds rf-off-$q-$r --question $q
    DEEPINFER_NO_REFEED=1 ds rf-on-$q-$r --question $q
  done
done
echo ALLDONE
