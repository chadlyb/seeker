#!/bin/zsh
# Waits for sweep-speed2, then tests the indexer change alone and speculative decoding on the small-batch path.
cd ~/deepinfer-smoke
while ! grep -q ALLDONE logs/sweep-speed2.log; do sleep 30; done
export DEEPINFER_HC_KERNEL=1
C=(--corpus corpus.txt --cache-gb 90 --prompt-tokens 8000 --native-only)
pc() { n=$1; shift; "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -E '"event": "(native|logits_sha)"' logs/speed-$n.log | tail -n 2 | sed -E 's/.*"sha": "([0-9a-f]+)".*/sha=\1/; s/.*"ms_token": ([0-9.]+).*"sync_wait_ms": ([0-9.]+), "host_ms": ([0-9.]+).*"syncs_per_token": (\{[^}]*\}).*/ms=\1 wait=\2 host=\3 \4/' | tr '\n' ' ')$(grep -E 'Traceback' logs/speed-$n.log)"; }
pc c2-base ./run-smoke.sh profile_compute.py $C
DEEPINFER_NO_INDEX_EVAL=1 pc c2-e2 ./run-smoke.sh profile_compute.py $C
DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 pc c2-e1e2 ./run-smoke.sh profile_compute.py $C
export DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1
D=(--corpus corpus.txt --temperature 1 --max-tokens 400 --warmup 100)
ds() { n=$1; shift; "$@" > logs/speed-$n.log 2>&1; echo "$n $(tail -n 1 logs/speed-$n.log | cut -c1-260)"; }
for r in a b; do
  ds ds-plain-prose-$r ./run-smoke.sh dspark_speed.py $D
  ds ds-spec-old-prose-$r ./run-smoke.sh dspark_speed.py $D --spec
  DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-prose-$r ./run-smoke.sh dspark_speed.py $D --spec
  ds ds-plain-code-$r ./run-smoke.sh dspark_speed.py $D --question code
  DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-code-$r ./run-smoke.sh dspark_speed.py $D --question code --spec
done
DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-thr02 ./run-smoke.sh dspark_speed.py $D --spec --threshold 0.2
DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-thr03 ./run-smoke.sh dspark_speed.py $D --spec --threshold 0.3
echo ALLDONE
