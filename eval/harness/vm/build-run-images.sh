#!/bin/sh
# Build custom-go/<task>:run images: the validated custom-go/<task>:validate images plus tmux, which
# Harbor's Terminus-2 agent needs inside the task container (approved 2026-10-28; see PINS.md).
#
#   build-run-images.sh            # all 12 tasks; prints each image's ID and the installed versions
#
# Packages come from Debian bookworm main via apt, which checks them against the signed Release file and
# the Debian archive keyring already in the image. Versions are pinned, so the build fails if they differ.
# The Dockerfile is passed on stdin with no build context (no context-sync issue, see the README).
set -eu
for img in $(docker images --format '{{.Repository}}:{{.Tag}}' | grep '^custom-go/.*:validate$' | sort); do
    t=${img#custom-go/}; t=${t%:validate}
    docker build -q -t "custom-go/$t:run" - >/dev/null <<EOF
FROM $img
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      tmux=3.3a-3 libevent-core-2.1-7=2.1.12-stable-8 libutempter0=1.2.1-3 \
 && rm -rf /var/lib/apt/lists/*
EOF
    v=$(docker run --rm --network none --entrypoint sh "custom-go/$t:run" -c 'tmux -V')
    echo "$t $(docker image inspect -f '{{.Id}}' "custom-go/$t:run") $v"
done
