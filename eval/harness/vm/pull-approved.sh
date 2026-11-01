#!/bin/sh
# Pull the approved SWE-bench task images by digest (from pins/round1-images.json, approved in PINS.md)
# and tag each as :latest, the name mini-swe-agent and the swebench scorer use.
#
#   pull-approved.sh [<instance-id regex>]      # default: all approved images
set -eu
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
PINS=$HOME/eval/data/swe-bench-verified-c104f840cc67f8b6eec6f759ebc8b2693d585d4a/round1-images.json
FILTER=${1:-.}
python3 - "$PINS" "$FILTER" <<'EOF' | while read -r img dig; do
import json, re, sys
for x in json.load(open(sys.argv[1])):
    if re.search(sys.argv[2], x["instance_id"]) and "digest" in x:
        print(x["image"], x["digest"])
EOF
    if docker image inspect "$img:latest" --format '{{join .RepoDigests " "}}' 2>/dev/null | grep -q "$dig"; then
        echo "[same] $img@$dig"
        continue
    fi
    docker pull -q "$img@$dig" >/dev/null
    docker tag "$img@$dig" "$img:latest"
    echo "[ok]   $img@$dig"
done
docker system df | head -2
