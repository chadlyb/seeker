#!/bin/bash
# Runs inside a throwaway container. Args: <id> <base|patch|gold> <hidden:0|1> "<test labels>" [python script under scripts/...]
ID=$1; MODE=$2; HIDDEN=$3; LABELS=$4; shift 4
R=/tmp/rv
source /opt/miniconda3/bin/activate testbed
cd /testbed
case $MODE in
  patch) git apply $R/patches/django__$ID.diff || { echo APPLY-FAIL; exit 9; } ;;
  gold)  git apply $R/gold/django__$ID.gold.diff || { echo APPLY-FAIL; exit 9; } ;;
esac
if [ "$HIDDEN" = 1 ]; then git apply $R/gold/django__$ID.test.diff || { echo TESTPATCH-FAIL; exit 9; }; fi
echo "### $ID mode=$MODE hidden=$HIDDEN py=$(python -V 2>&1) head=$(git rev-parse --short HEAD)"
git status --short | head
export PYTHONIOENCODING=utf-8 LANG=C.UTF-8 LC_ALL=C.UTF-8
if [ -n "$LABELS" ]; then
  cd tests && python runtests.py --settings=test_sqlite --parallel 4 $LABELS 2>&1 | grep -E '^(FAIL|ERROR):|^Ran |^OK|^FAILED|^System check|Error:' 
  cd ..
fi
for s in "$@"; do
  echo "--- script $s"
  (cd /tmp && PYTHONPATH=/testbed:/testbed/tests python $R/scripts/$s 2>&1 | tail -60)
done
