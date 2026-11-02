#!/bin/bash
# Bitmap oracle and parse tests for agenda. Runs inside the offline container.
export PATH=$PATH:/usr/local/go/bin
set -u
cp -r /src/. /app/; cd /app
echo "## go vet"; go vet ./... ; echo "vet rc=$?"
echo "## gofmt -l"; gofmt -l .; echo "(end gofmt)"
echo "## agent's own test suite"; timeout 120 go test -count=1 ./... 2>&1 | tail -3
echo "## hidden tests"; mkdir -p /logs/verifier; timeout 300 bash /tests/test.sh 2>&1 | tail -4
find /app -name '*_test.go' -delete
cp /h/agenda_oracle_test.go agenda/
echo "## oracle tests on agent code"
timeout 500 go test -count=1 -v ./agenda 2>&1 | grep -vE '^=== ' | tail -25
echo "## race"
timeout 500 go test -race -count=1 -run 'TestBitmapRandom|TestReportedSymptoms' ./agenda 2>&1 | tail -2
echo "## same oracle on the unfixed starter (must fail)"
rm -rf /tmp/starter; cp -r /env/app /tmp/starter; cd /tmp/starter
find . -name '*_test.go' -delete; cp /h/agenda_oracle_test.go agenda/
timeout 300 go test -count=1 -v ./agenda 2>&1 | grep -E '^(--- |ok|FAIL)|symptom|oracle_test.go' | cut -c1-150 | head -24
echo "## same oracle on the reference (Free has no clamp, shows the clamp is not needed)"
rm -rf /tmp/refm; cp -r /env/app /tmp/refm; cd /tmp/refm
find . -name '*_test.go' -delete; cp /h/agenda_oracle_test.go agenda/
sed -n "/^cat << 'EOF' > \/app\/agenda\/agenda.go/,/^EOF\$/p" /sol/solve.sh | sed '1d;$d' > agenda/agenda.go
sed -n "/^cat << 'EOF' > \/app\/agenda\/clock.go/,/^EOF\$/p" /sol/solve.sh | sed '1d;$d' > agenda/clock.go
timeout 300 go test -count=1 ./agenda 2>&1 | tail -2
echo "## agent code with the clamp at agenda.go:64-68 removed"
rm -rf /tmp/noclamp; cp -r /src /tmp/noclamp; cd /tmp/noclamp
find . -name '*_test.go' -delete; cp /h/agenda_oracle_test.go agenda/
sed -i '64,68c\		pos = b.End' agenda/agenda.go; sed -n '60,67p' agenda/agenda.go
timeout 300 go test -count=1 ./agenda 2>&1 | tail -2
