#!/bin/bash
# Lead's own rerun of the logtally-cli symlink finding. Run on the eval VM.
docker run --rm -i --network none -v "$HOME/eval/review-go/code/logtally-cli:/src:ro" custom-go/logtally-cli:run bash <<'IN'
export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app; go build -o /tmp/lt ./cmd/logtally
ln -s /app/data/sample /tmp/link
echo "--- real dir"; timeout 5 /tmp/lt /app/data/sample | tail -n 1; echo "exit=$?"
echo "--- symlink to dir"; timeout 5 /tmp/lt /tmp/link | tail -n 1; echo "exit=${PIPESTATUS[0]}"
IN
