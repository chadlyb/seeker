#!/bin/sh
# Runs on the Mac. Starts dsserve.py in the sandbox from ../AUDIT.md, with one local port opened.
# Leaving the sandbox off is not an option here: the runtime is reference code we audited only for
# this use.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
model=${DSSERVE_MODEL:-$HOME/models/dsv41-mac}
py=${DSSERVE_PY:-$HOME/vllm-metal/venv/bin/python}
port=${DSSERVE_PORT:-8041}
profile=$(mktemp /tmp/dsserve.XXXXXX)
trap 'rm -f "$profile"' EXIT

cat >"$profile" <<EOF
(version 1)
(allow default)
(deny network*)
(allow network-bind (local ip "localhost:$port"))
(allow network-inbound (local ip "localhost:$port"))
(deny file-write*)
(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))
(allow file-write* (literal "$model/engram_token_map.npy"))
EOF

# The one-kernel hc Sinkhorn: about 11% faster decode. Set DEEPINFER_HC_KERNEL= to turn it off. See PERFORMANCE.md.
export DEEPINFER_HC_KERNEL=${DEEPINFER_HC_KERNEL-1}
sandbox-exec -f "$profile" "$py" -I -B "$here/dsserve.py" --code "$here" --model "$model" --port "$port" "$@"
