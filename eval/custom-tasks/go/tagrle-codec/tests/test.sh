#!/bin/bash
# Verifier for custom-go/tagrle-codec.
# Copies the hidden Go tests into the module, runs them with the race detector,
# writes 1 or 0 to /logs/verifier/reward.txt and prints "PASSED x/y".
set -u
mkdir -p /logs/verifier
cd /app || { echo "no /app"; echo 0 > /logs/verifier/reward.txt; exit 0; }

# Any test files the agent wrote are replaced by the hidden tests.
find /app -name '*_test.go' -type f -delete
cp /tests/tagrle_test.go /app/tagrle_test.go

go test -race -count=1 -json ./... > /logs/verifier/go-test.json 2> /logs/verifier/go-test.stderr
RC=$?

PASS=$(grep -c '"Action":"pass".*"Test":"' /logs/verifier/go-test.json)
FAIL=$(grep -c '"Action":"fail".*"Test":"' /logs/verifier/go-test.json)
TOTAL=$((PASS + FAIL))

# Show build errors and failing test output for humans reading the log.
cat /logs/verifier/go-test.stderr
grep -E '"Output":".*(--- FAIL|FAIL|panic:|\.go:[0-9]+:|cannot|undefined)' /logs/verifier/go-test.json | head -150

echo "PASSED ${PASS}/${TOTAL}"
if [ "$RC" -eq 0 ] && [ "$PASS" -gt 0 ] && [ "$FAIL" -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
