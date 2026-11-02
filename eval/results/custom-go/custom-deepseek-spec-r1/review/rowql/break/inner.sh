#!/bin/bash
# Runs inside the offline container. usage: inner.sh <src> <label>
export PATH=$PATH:/usr/local/go/bin
cp -r "$1"/. /app/; cd /app
mkdir -p cmd/drv; cp /break/drv.go cmd/drv/main.go
go build -o /tmp/drv ./cmd/drv || exit 9
/tmp/drv gen 20261101 60000 > /out/queries.jsonl
cat /break/hand.jsonl >> /out/queries.jsonl
timeout 300 /tmp/drv diff /out/queries.jsonl > /out/diff.$2.txt; echo "diff rc=$?"
echo "== deep"; timeout 120 /tmp/drv deep 2>&1 | head -8
echo "== bench"; timeout 500 /tmp/drv bench
