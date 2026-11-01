#!/bin/bash
# Verifier for custom-go/agenda-bugfix.
set -u
mkdir -p /logs/verifier
cd /app || { echo "no /app"; echo 0 > /logs/verifier/reward.txt; exit 0; }

# Replace the starter/agent tests with the hidden suite.
find /app -name '*_test.go' -type f -delete
mkdir -p /app/agenda
cp /tests/agenda_test.go /app/agenda/agenda_test.go

go test -race -count=1 -json ./... > /logs/verifier/go-test.json 2> /logs/verifier/go-test.stderr
RC=$?

PASS=$(grep -c '"Action":"pass".*"Test":"' /logs/verifier/go-test.json)
FAIL=$(grep -c '"Action":"fail".*"Test":"' /logs/verifier/go-test.json)
TOTAL=$((PASS + FAIL))

cat /logs/verifier/go-test.stderr
grep -E '"Output":".*(--- FAIL|FAIL|panic:|\.go:[0-9]+:|cannot|undefined)' /logs/verifier/go-test.json | head -150

echo "PASSED ${PASS}/${TOTAL}"
if [ "$RC" -eq 0 ] && [ "$PASS" -gt 0 ] && [ "$FAIL" -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
