#!/bin/bash
# Lead's own reruns of the reviewers' main findings. Run on the eval VM.
set -u
docker run --rm -i --network none -v "$HOME/eval/review-go/code/rowql:/src:ro" custom-go/rowql:run bash <<'IN'
export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app
mkdir -p /tmp/d; printf 'id,v\n1,\n2,true\n3,false\n' > /tmp/d/t.csv
go build -o /tmp/rq ./cmd/rowql
echo "--- where not v (null row 1 should stay if not null is true)"; /tmp/rq -d /tmp/d 'from t | where not v'; echo "exit=$?"
echo "--- derive n = not v"; /tmp/rq -d /tmp/d 'from t | derive n = not v'; echo "exit=$?"
echo "--- drop v, v"; /tmp/rq -d /tmp/d 'from t | drop v, v'; echo "exit=$?"
echo "--- lone bool min"; /tmp/rq -d /tmp/d 'from t | group id agg m = min(v)'; echo "exit=$?"
for n in 25000 50000 100000; do
  { echo a; i=$n; while [ $i -gt 0 ]; do echo $i; i=$((i-1)); done; } > /tmp/d/big.csv
  s=$(date +%s.%N); /tmp/rq -d /tmp/d 'from big | sort a | take 1' >/dev/null; e=$(date +%s.%N)
  echo "--- sort reversed $n rows: $(echo "$e - $s" | awk '{print $1-$3}') s"
done
IN
