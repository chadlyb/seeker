#!/bin/bash
# Runs in the offline container: review suite under the race detector.
export PATH=$PATH:/usr/local/go/bin
cp -r /src/. /app/; cd /app; cp /tests/model_test.go /tests/stress_test.go .
timeout "${SUITE_TIMEOUT:-500}" go test -race -count="${COUNT:-20}" -cpu 1,2,12 -timeout 480s . 2>&1 | tail -30
