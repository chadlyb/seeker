#!/bin/bash
# Runs in the offline container. $1 = agent|reference. No race detector.
export PATH=$PATH:/usr/local/go/bin
cd /app
if [ "$1" = reference ]; then bash /ref/solve.sh; else cp -r /src/. /app/; fi
cp /tests/scale_test.go /tests/stress_test.go /tests/model_test.go .
go test -c -o /tmp/d.test . || exit 1
for t in TestScaleIndependent TestScaleChain TestScaleFanIn TestScaleCycleMessage TestObs; do
  timeout 280 /tmp/d.test -test.run "^$t" -test.timeout 270s 2>&1 | grep -vE "^(PASS|ok)$"
done
