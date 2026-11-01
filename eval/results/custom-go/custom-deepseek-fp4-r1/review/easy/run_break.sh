#!/bin/bash
# Runs on the Linux VM. Runs hidden tests, vet, gofmt and the break tests for
# each task in its prebuilt image, with no network. Code folders stay read-only.
# Expects the three *_break_test.go files beside this script.
# Reference solutions come from the task's solution/solve.sh.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TASKS=~/eval/custom-tasks-run/go
CODE=~/eval/review-go/code

# Extract the first heredoc after the "cat ... > $2" line of solve.sh $1.
extract() { awk -v t="$2" 'index($0,"cat << '"'"'EOF'"'"' > " t){f=1;next} /^EOF$/{f=0} f' "$1"; }
mkdir -p "$HERE/ref"
extract $TASKS/tagrle-codec/solution/solve.sh /app/tagrle.go | sed 's/^package tagrle$/package refimpl/' > "$HERE/ref/tagrle_ref.go"
extract $TASKS/logtally-cli/solution/solve.sh /app/cmd/logtally/main.go > "$HERE/ref/logtally_ref.go"

run() { # task, inner script
  timeout 900 docker run --rm --network none --memory 12g \
    -v "$CODE/$1":/src:ro -v "$TASKS/$1/tests":/hidden:ro -v "$HERE":/break:ro \
    "custom-go/$1:run" bash -c 'cp -r /src/. /app/ && cd /app && export PATH=$PATH:/usr/local/go/bin && '"$2"
}

echo "=== tagrle-codec"
run tagrle-codec '
echo "--- gofmt:"; gofmt -l .; echo "--- vet:"; go vet ./...
mkdir -p /tmp/hid && cp -r /app/. /tmp/hid/ && cd /tmp/hid && find . -name "*_test.go" -delete && cp /hidden/tagrle_test.go . && echo "--- hidden:" && go test -race -count=1 ./... 2>&1 | tail -5
cd /app && mkdir refimpl && cp /break/ref/tagrle_ref.go refimpl/ref.go && cp /break/tagrle_break_test.go break_test.go
echo "--- break:"; timeout 600 go test -count=1 -v -timeout 580s . 2>&1 | tail -40'

echo "=== logtally-cli"
run logtally-cli '
echo "--- gofmt:"; gofmt -l .; echo "--- vet:"; go vet ./...
mkdir -p /tmp/hid && cp -r /app/. /tmp/hid/ && cd /tmp/hid && find . -name "*_test.go" -delete && cp /hidden/main_test.go cmd/logtally/ && echo "--- hidden:" && (cd cmd/logtally && go test -race -count=1 . 2>&1 | tail -5)
cd /app && mkdir -p refcmd/logtally && cp /break/ref/logtally_ref.go refcmd/logtally/main.go && mkdir -p breakt && cp /break/logtally_break_test.go breakt/break_test.go
echo "--- sample:"; go run ./cmd/logtally data/sample
echo "--- break:"; timeout 600 go test -count=1 -v -timeout 580s ./breakt 2>&1 | tail -70'

echo "=== agenda-bugfix"
run agenda-bugfix '
echo "--- gofmt:"; gofmt -l .; echo "--- vet:"; go vet ./...
mkdir -p /tmp/hid && cp -r /app/. /tmp/hid/ && cd /tmp/hid && find . -name "*_test.go" -delete && cp /hidden/agenda_test.go agenda/ && echo "--- hidden:" && go test -race -count=1 ./... 2>&1 | tail -5
cd /app && cp /break/agenda_break_test.go agenda/break_test.go
echo "--- break:"; timeout 600 go test -count=1 -v -timeout 580s ./agenda 2>&1 | grep -vE "^=== |^--- PASS: Test(Merge(Disjoint|Touching)|FreeMiddle|ParseFormat|ParseRejects)" | tail -30'
