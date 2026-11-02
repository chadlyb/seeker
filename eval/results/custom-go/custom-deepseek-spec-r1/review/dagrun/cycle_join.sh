#!/bin/bash
# Runs in the offline container: swaps the hand-written join for strings.Join.
export PATH=$PATH:/usr/local/go/bin
cp -r /src/. /app/; cd /app
sed -i "s/join(cycle))/strings.Join(cycle, \" -> \"))/" dagrun.go
sed -i "s/^\t\"fmt\"$/\t\"fmt\"\n\t\"strings\"/" dagrun.go
cp /tests/*_test.go .
CYCLES=50000,200000 timeout 150 go test -run TestScaleCycleMessage -v . | grep -E "cycle|FAIL|undefined"
