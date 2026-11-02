#!/bin/bash
# Differential test of tagrle against the reference. Runs inside the offline container.
export PATH=$PATH:/usr/local/go/bin
set -u
cp -r /src/. /app/; cd /app
echo "## go vet"; go vet ./... ; echo "vet rc=$?"
echo "## gofmt -l"; gofmt -l .; echo "(end gofmt)"
echo "## hidden tests"; mkdir -p /logs/verifier; timeout 300 bash /tests/test.sh 2>&1 | tail -5
find /app -name '*_test.go' -delete
mkdir -p ref
sed -n "/^cat << 'EOF' > \/app\/tagrle.go/,/^EOF\$/p" /sol/solve.sh | sed '1d;$d' | sed 's/^package tagrle/package ref/' > ref/ref.go
cp /h/tagrle_diff_test.go .
echo "## differential"
timeout 500 go test -count=1 -v -run 'Test' . 2>&1 | grep -vE '^=== ' | tail -30
echo "## native fuzz 30s each"
timeout 60 go test -run XXX -fuzz 'FuzzDiffDecode$' -fuzztime 30s . 2>&1 | tail -3
timeout 60 go test -run XXX -fuzz 'FuzzDiffEncode$' -fuzztime 30s . 2>&1 | tail -3
echo "## harness sensitivity: mutate agent code and expect failures"
for m in 's/count < 4/count < 3/' 's/run > 999/run > 1000/' 's/i+2 >= len(s)/i+3 >= len(s)/' "s/b != '%'/true/"; do
  cp /src/tagrle.go tagrle.go; sed -i "$m" tagrle.go
  timeout 120 go test -count=1 -run 'TestAllCounts|TestEncodeAllRuns|TestExhaustiveDecodeBytes' . 2>&1 | grep -E '^(ok|FAIL|--- FAIL)|tagrle_diff_test' | head -2 | cut -c1-140 | sed "s|^|[$m] |"
done
