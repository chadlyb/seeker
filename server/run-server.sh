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

# Speed defaults, each turned off by setting it to empty, e.g. DEEPINFER_ENABLE_MTP_VARLEN= . See PERFORMANCE.md.
# Together they decoded about 1.5x faster in real agent sessions.
#   DEEPINFER_HC_KERNEL: the one-kernel hc Sinkhorn.
#   DEEPINFER_ENABLE_MTP_VARLEN: DSpark speculative decoding.
#   DEEPINFER_ASYNC_EXPERTS, DEEPINFER_NO_INDEX_EVAL, DEEPINFER_SMALL_BATCH: the speed patches in speed_patches.py.
#   DEEPINFER_SPEC_BATCH: expert guesses during small batches, about 5% more in short tests. Needs DEEPINFER_SMALL_BATCH.
#   DEEPINFER_FAST_SAMPLING: cheaper host sampling, the same distribution. About 2.5% more in DSpark decoding.
#   DEEPINFER_NO_REFEED: repair the state after a partial DSpark accept instead of feeding again. 5-14% more.
export DEEPINFER_HC_KERNEL=${DEEPINFER_HC_KERNEL-1}
export DEEPINFER_ENABLE_MTP_VARLEN=${DEEPINFER_ENABLE_MTP_VARLEN-1}
export DEEPINFER_ASYNC_EXPERTS=${DEEPINFER_ASYNC_EXPERTS-1}
export DEEPINFER_NO_INDEX_EVAL=${DEEPINFER_NO_INDEX_EVAL-1}
export DEEPINFER_SMALL_BATCH=${DEEPINFER_SMALL_BATCH-8}
export DEEPINFER_SPEC_BATCH=${DEEPINFER_SPEC_BATCH-1}
export DEEPINFER_FAST_SAMPLING=${DEEPINFER_FAST_SAMPLING-1}
export DEEPINFER_NO_REFEED=${DEEPINFER_NO_REFEED-1}
# Python runs from pyhost, a main program built here against the current macOS SDK: started from
# the venv's own python (built against an older SDK), Metal work ran about 40% slower (pyhost.c).
# It is built outside the sandbox, when missing or older than its source; without it, the venv's
# python runs as before.
host="$here/pyhost"
if [ ! -x "$host" ] || [ "$here/pyhost.c" -nt "$host" ]; then
    inc=$("$py" -I -c 'import sysconfig; print(sysconfig.get_config_var("INCLUDEPY"))')
    lib=$("$py" -I -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
    ver=$("$py" -I -c 'import sysconfig; print(sysconfig.get_config_var("LDVERSION"))')
    clang -O2 "$here/pyhost.c" -o "$host" -I "$inc" -L "$lib" "-lpython$ver" -Wl,-rpath,"$lib" || rm -f "$host"
fi
if [ -x "$host" ]; then
    DSN_PYTHON="$py" sandbox-exec -f "$profile" "$host" -I -B "$here/dsserve.py" --code "$here" --model "$model" --port "$port" "$@"
else
    sandbox-exec -f "$profile" "$py" -I -B "$here/dsserve.py" --code "$here" --model "$model" --port "$port" "$@"
fi
