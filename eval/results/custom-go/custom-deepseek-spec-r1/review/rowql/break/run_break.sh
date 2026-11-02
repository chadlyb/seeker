#!/bin/bash
# usage: run_break.sh <srcdir-in-container> [maxlines]; runs break tests with -race.
export PATH=$PATH:/usr/local/go/bin
cp -r "$1"/. /app/; cd /app
find . -name '*_test.go' -delete
cp /break/break_test.go ./break_test.go
timeout 300 go test -race -count=1 . 2>&1 | head -${2:-120}
