#!/bin/sh
# Runs on the Mac. Applies the sandbox from ../AUDIT.md: no network, and no file writes outside
# the temp folders and the one file the runtime caches in the build folder.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
model=${DSSMOKE_MODEL:-$HOME/models/dsv41-mac}
py=${DSSMOKE_PY:-$HOME/vllm-metal/venv/bin/python}
profile=$(mktemp /tmp/dssmoke.XXXXXX)
trap 'rm -f "$profile"' EXIT

cat >"$profile" <<EOF
(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))
(allow file-write* (literal "$model/engram_token_map.npy"))
EOF

script=$1
shift
sandbox-exec -f "$profile" "$py" -I -B "$here/$script" --code "$here" --model "$model" "$@"
