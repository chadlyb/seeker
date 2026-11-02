#!/bin/zsh
# Tests guessing experts further ahead in the real runtime, on plain decoding and on speculative decoding.
cd ~/deepinfer-smoke
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1
P=(--corpus corpus.txt --cache-gb 90 --tokens 300 --warmup 100 --replay 20)
D=(--corpus corpus.txt --temperature 1 --max-tokens 400 --warmup 100 --spec)
pd() { n=$1; shift; ./run-smoke.sh profile_decode.py $P "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -E '"label": "decode"' logs/speed-$n.log | sed -E 's/.*"tok_s": ([0-9.]+).*"ssd_wait_ms": ([0-9.]+), "misses": ([0-9.]+).*"spec_hits": ([0-9.]+).*"spec_GB_token": ([0-9.]+), "read_GB_s": ([0-9.]+).*/tok_s=\1 ssd=\2 miss=\3 spec=\4 specGB=\5 GBs=\6/')$(grep -E 'Traceback' logs/speed-$n.log)"; }
ds() { n=$1; shift; ./run-smoke.sh dspark_speed.py $D "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -c Traceback logs/speed-$n.log) $(tail -n 1 logs/speed-$n.log | cut -c1-260)"; }
for r in a b; do
  pd hz1-$r
  DEEPINFER_SPEC_HORIZON=2 pd hz2-$r
  DEEPINFER_SPEC_HORIZON=3 pd hz3-$r
  DEEPINFER_SPEC_HORIZON=5 pd hz5-$r
done
export DEEPINFER_SMALL_BATCH=8
for r in a b; do
  ds hzds-none-$r
  DEEPINFER_SPEC_BATCH=1 ds hzds-h1-$r
  DEEPINFER_SPEC_BATCH=1 DEEPINFER_SPEC_HORIZON=2 ds hzds-h2-$r
  DEEPINFER_SPEC_BATCH=1 DEEPINFER_SPEC_HORIZON=3 ds hzds-h3-$r
done
echo ALLDONE
