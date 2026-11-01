#!/bin/sh
# Make run copies of the custom Go tasks for Harbor model runs.
#
#   prep-custom-run.sh            # writes ~/eval/custom-tasks-run/go/<task>/
#
# Each copy uses the prebuilt run image (custom-go/<task>:run = the validated image plus tmux, see
# build-run-images.sh) and removes networking with a task-level compose override (network_mode: none) instead of
# Harbor's egress-control sidecar, whose gogost/gost image is not approved. The originals stay unchanged.
set -eu
SRC=$HOME/eval/custom-tasks/go
DST=$HOME/eval/custom-tasks-run/go
rm -rf "$DST"; mkdir -p "$DST"
for d in "$SRC"/*/; do
    t=$(basename "$d")
    docker image inspect "custom-go/$t:run" >/dev/null
    cp -r "$d" "$DST/$t"
    # allow_internet = false would start the egress sidecar; networking is removed by the compose file below
    sed -i '/^allow_internet = /d' "$DST/$t/task.toml"
    sed -i "s|^\[environment\]\$|[environment]\ndocker_image = \"custom-go/$t:run\"|" "$DST/$t/task.toml"
    cat > "$DST/$t/environment/docker-compose.yaml" <<EOF
services:
  main:
    network_mode: none
    pull_policy: never
EOF
    echo "$t: $(grep -c '^docker_image = ' "$DST/$t/task.toml") image line, $(grep -c '^allow_internet' "$DST/$t/task.toml") allow_internet lines"
done
