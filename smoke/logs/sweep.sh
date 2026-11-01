#!/bin/zsh
# Runs each configuration in a fresh process, one at a time.
cd ~/deepinfer-smoke
V=${OMLX_BACKEND:?set OMLX_BACKEND to the oMLX backend folder}
A=(--corpus corpus.txt --tokens 300 --warmup 100 --replay 20)
run() { n=$1; shift; echo "=== $n $(date +%T)"; "$@" 2>&1 | tee logs/profile-$n.log | grep -E '"event"|Traceback|Error' | cut -c1-400; sysctl -n vm.swapusage; }
run clean64 ./run-smoke.sh profile_decode.py $A --cache-gb 64 --cprofile
run c32 ./run-smoke.sh profile_decode.py $A --cache-gb 32
run c90 ./run-smoke.sh profile_decode.py $A --cache-gb 90
run spec0 ./run-smoke.sh profile_decode.py $A --cache-gb 64 --spec-k 0
run spec8 ./run-smoke.sh profile_decode.py $A --cache-gb 64 --spec-k 8
DEEPINFER_PAGE_CACHE=1 run pagecache ./run-smoke.sh profile_decode.py $A --cache-gb 64
DSSMOKE_PY=$V/bin/python3 run omlx ./run-smoke.sh profile_decode.py $A --cache-gb 64
echo ALLDONE
