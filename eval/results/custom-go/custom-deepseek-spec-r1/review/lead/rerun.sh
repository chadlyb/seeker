#!/bin/bash
# Lead reruns of the reviewers main findings. Run on the eval VM.
set -u
H=$HOME/eval/review-b
docker run --rm -i --network none -v "$H/code/rowql:/src:ro" -v "$H/lead/rowql-in.sh:/in.sh:ro" custom-go/rowql:run bash /in.sh
docker run --rm -i --network none -v "$H/code/logtally-cli:/src:ro" custom-go/logtally-cli:run bash <<"IN"
export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app; go build -o /tmp/lt ./cmd/logtally
mkdir -p /tmp/t; { printf "2025-01-01T00:00:00Z INFO svc: "; head -c 1048576 /dev/zero | tr "\0" a; echo; } > /tmp/t/big.log
echo "--- 1 MiB message line"; timeout 20 /tmp/lt /tmp/t; echo "exit=$?"
IN
