#!/bin/bash
# Bench plus CLI proofs inside the offline container. usage: inner2.sh <src>
export PATH=$PATH:/usr/local/go/bin
cp -r "$1"/. /app/; cd /app
mkdir -p cmd/drv; cp /break/drv.go cmd/drv/main.go
go build -o /tmp/drv ./cmd/drv || exit 9
go build -o /tmp/rowql ./cmd/rowql || exit 9
mkdir -p /tmp/c; printf 'a,b\nx\0s:y,z\nx,y\0s:z\n' > /tmp/c/n.csv
r() { echo "\$ rowql $*"; /tmp/rowql "$@" 2>&1 | od -c | sed -n 1,0p; /tmp/rowql "$@"; echo "[exit $?]"; }
r 'from nosuch | keep a, a'
r 'from orders | where 1 | keep id, id'
r 'from orders | where nope | keep id, id'
r 'from orders | keep id, id'
echo '$ rowql -d /tmp/c "from n | group a, b agg k = count()"  (NUL shown as @)'
/tmp/rowql -d /tmp/c 'from n | group a, b agg k = count()' | tr '\000' '@'
echo '$ 40 runs of: from orders | where zz1 = 1 and zz2 = 2 and zz3 = 3 (stderr, uniq -c)'
for i in $(seq 40); do /tmp/rowql 'from orders | where zz1 = 1 and zz2 = 2 and zz3 = 3' 2>&1; done | sort | uniq -c
echo "== bench"
timeout 300 /tmp/drv bench | grep -E 'sort k  |from big  '
