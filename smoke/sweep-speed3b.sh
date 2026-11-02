#!/bin/zsh
# Compares speculative decoding on the small-batch path with plain decoding, at temperature 1.
cd ~/deepinfer-smoke
export DEEPINFER_HC_KERNEL=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1
D=(--corpus corpus.txt --temperature 1 --max-tokens 400 --warmup 100)
ds() { n=$1; shift; "$@" > logs/speed-$n.log 2>&1; echo "$n $(grep -c Traceback logs/speed-$n.log) done"; }
for r in a b; do
  ds ds-plain-prose-$r ./run-smoke.sh dspark_speed.py $D
  ds ds-spec-old-prose-$r ./run-smoke.sh dspark_speed.py $D --spec
  DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-prose-$r ./run-smoke.sh dspark_speed.py $D --spec
  ds ds-plain-code-$r ./run-smoke.sh dspark_speed.py $D --question code
  DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-code-$r ./run-smoke.sh dspark_speed.py $D --question code --spec
done
DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-thr02 ./run-smoke.sh dspark_speed.py $D --spec --threshold 0.2
DEEPINFER_SMALL_BATCH=8 ds ds-spec-small-thr03 ./run-smoke.sh dspark_speed.py $D --spec --threshold 0.3
echo ALLDONE >> logs/sweep-speed3.log
echo ALLDONE
