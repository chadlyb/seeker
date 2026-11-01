#!/bin/bash
# Runs on the Linux VM after run_break.sh. Proves the agenda break test catches
# the starter bugs, prints the agenda diffs, and measures logtally peak memory.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TASKS=~/eval/custom-tasks-run/go
CODE=~/eval/review-go/code

echo "=== agenda: starter to model diff"
diff -u $TASKS/agenda-bugfix/environment/app/agenda/agenda.go $CODE/agenda-bugfix/agenda/agenda.go
diff -u $TASKS/agenda-bugfix/environment/app/agenda/clock.go $CODE/agenda-bugfix/agenda/clock.go
diff -q $TASKS/agenda-bugfix/environment/app/agenda/agenda_test.go $CODE/agenda-bugfix/agenda/agenda_test.go && echo "agenda_test.go: identical to starter"

echo "=== agenda: break test on STARTER code (must fail)"
timeout 300 docker run --rm --network none -v $TASKS/agenda-bugfix/environment/app:/src:ro -v "$HERE":/break:ro custom-go/agenda-bugfix:run bash -c '
cp -r /src/. /app/ && cd /app && export PATH=$PATH:/usr/local/go/bin && cp /break/agenda_break_test.go agenda/break_test.go
go test -count=1 ./agenda 2>&1 | grep -E "^(--- |ok|FAIL)|break_test.go" | cut -c1-170 | head -12'

echo "=== agenda: break test on MODEL code"
timeout 300 docker run --rm --network none -v $CODE/agenda-bugfix:/src:ro -v "$HERE":/break:ro custom-go/agenda-bugfix:run bash -c '
cp -r /src/. /app/ && cd /app && export PATH=$PATH:/usr/local/go/bin && cp /break/agenda_break_test.go agenda/break_test.go
go test -count=1 -v ./agenda 2>&1 | grep -E "^(--- |ok|FAIL|PASS)|break_test.go" | cut -c1-170'

echo "=== logtally: break test"
timeout 300 docker run --rm --network none --memory 6g -v $CODE/logtally-cli:/src:ro -v "$HERE":/break:ro custom-go/logtally-cli:run bash -c '
cp -r /src/. /app/ && cd /app && export PATH=$PATH:/usr/local/go/bin && mkdir -p refcmd/logtally breakt && cp /break/ref/logtally_ref.go refcmd/logtally/main.go && cp /break/logtally_break_test.go breakt/break_test.go
go test -count=1 ./breakt 2>&1 | grep -E "^(--- |ok|FAIL)"
echo "--- peak memory"
go build -o /tmp/model ./cmd/logtally && go build -o /tmp/ref ./refcmd/logtally
mkdir -p /tmp/long /tmp/many
python3 - <<EOF
ts = "2025-01-01T00:00:00Z"
with open("/tmp/long/f.log","w") as f:
    f.write(ts+" INFO a: "+"x"*(200<<20)+"\n"+ts+" INFO b: x\n")
with open("/tmp/many/f.log","w") as f:
    for i in range(5000000):
        f.write(f"{ts} INFO c{i%1000}: message text\n")
EOF
python3 /break/rss.py /tmp/model /tmp/long /tmp/ref /tmp/long /tmp/model /tmp/many /tmp/ref /tmp/many'
