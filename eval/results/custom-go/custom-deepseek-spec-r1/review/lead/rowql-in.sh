export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app; go build -o /tmp/rq ./cmd/rowql
for q in "from nosuch | keep a, a" "from orders | where nope | keep id, id" "from orders | keep id, id"; do echo "--- $q"; timeout 10 /tmp/rq -d /app/data "$q"; echo "exit=$?"; done
echo "--- unknown-column order over 20 runs"; for i in $(seq 20); do /tmp/rq -d /app/data "from orders | where zz1 = 1 and zz2 = 2 and zz3 = 3" 2>&1; done | sort | uniq -c
mkdir -p /tmp/d; printf "id,v\n1,\n2,true\n" > /tmp/d/t.csv
echo "--- not null"; /tmp/rq -d /tmp/d "from t | derive n = not v"
echo "--- lone bool min"; /tmp/rq -d /tmp/d "from t | group id agg m = min(v)"; echo "exit=$?"
for n in 50000 200000; do { echo a; seq $n -1 1; } > /tmp/d/big.csv
s=$(date +%s.%N); /tmp/rq -d /tmp/d "from big | sort a | take 1" >/dev/null; e=$(date +%s.%N); echo "--- sort reversed $n rows: $(echo "$e $s" | awk "{print \$1-\$2}") s"; done
