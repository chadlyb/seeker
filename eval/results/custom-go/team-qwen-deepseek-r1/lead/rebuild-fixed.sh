#!/bin/bash
# Rebuild Qwen's fixed code by replaying the fix sessions, then rerun the hidden tests and check each claim.
cd ~/eval/review-go/team
mkdir -p fixed
for t in rowql tinyvm-interp; do
  d=$(ls -d ~/eval/runs/tb/team-qwen-deepseek-r1/$t/*/)
  python3 -I ../replay.py $d/agent/trajectory.json fix-$t.sh
  docker rm -f rf-$t >/dev/null 2>&1
  docker create --name rf-$t --network none -w /app custom-go/team-$t:run sleep 3600 >/dev/null; docker start rf-$t >/dev/null
  docker cp fix-$t.sh rf-$t:/tmp/replay.sh
  timeout 240 docker exec rf-$t bash -c "export PATH=\$PATH:/usr/local/go/bin; cd /app && ulimit -t 30; bash /tmp/replay.sh </dev/null >/tmp/replay.out 2>&1; echo rc=\$?; find . -name '*_test.go' -delete; find . -type f -perm -u+x -size +500k -delete; gofmt -l . | head; go vet ./... 2>&1 | head -3"
  rm -rf fixed/$t; mkdir -p fixed/$t; docker cp rf-$t:/app/. fixed/$t/
  if [ $t = rowql ]; then docker exec -i rf-$t bash <<'IN'
export PATH=$PATH:/usr/local/go/bin; cd /app; go build -o /tmp/rq ./cmd/rowql
q() { printf '%s => ' "$1"; timeout 5 /tmp/rq -d ${2:-/app/data} "$1" 2>&1 | tr '\n' '|' | cut -c1-100; echo " rc=${PIPESTATUS[0]}"; }
q 'from orders | where 1 = 1 = 1'
q 'from orders | where amount < 100 = true | keep customer | take 1'
q 'from orders | take 99999999999999999999 | keep customer | take 1'
q 'from orders | take 5.0 | keep customer | take 1'
mkdir -p /tmp/w; cp /app/data/*.csv /tmp/w/; mkfifo /tmp/w/p.csv; ln -s /nonexistent /tmp/w/x.csv; q 'from orders | take 1 | keep customer' /tmp/w
IN
  fi
  docker cp ~/eval/custom-tasks-run/go/$t/tests rf-$t:/tests
  docker exec rf-$t bash -c "export PATH=\$PATH:/usr/local/go/bin; bash /tests/test.sh | grep -E '^PASSED'; cat /logs/verifier/reward.txt"
  docker rm -f rf-$t >/dev/null
  diff -ru code/$t fixed/$t | grep -E '^[-+]' | grep -vE '^(\+\+\+|---)' | wc -l
done
diff -ruw code/tinyvm-interp fixed/tinyvm-interp | cut -c1-120 | head -50
diff -ruw code/rowql fixed/rowql | cut -c1-120 | head -120
