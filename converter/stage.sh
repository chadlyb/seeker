#!/usr/bin/env bash
# Runs on the PC, from Git Bash. Feeds the NAS copy of the checkpoint to dsconvert.py on the Mac,
# a few shards at a time, because the Mac can't reach the NAS and can't hold source and build at once.
#
#   stage.sh init           copy the converter, small files and shard headers to the Mac
#   stage.sh push SHARD...  copy the named shards to the Mac
#   stage.sh run            loop until done: push what's needed, convert it, prune finished shards
set -euo pipefail

src=${DSCONVERT_SRC:-/n/ai-models/DeepSeek-V4.1-Flash-1017}
stage=${DSCONVERT_STAGE:-'~/models/dsv41-stage'}
out=${DSCONVERT_OUT:-'~/models/dsv41-mac'}
tool=${DSCONVERT_TOOL:-'~/dsconvert'}
py=${DSCONVERT_PY:-'~/vllm-metal/venv/bin/python'}
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$src/model.safetensors.index.json" ]; then
    echo "no checkpoint at $src" >&2
    exit 2
fi
ssh_opts=(-n -o ClearAllForwardings=yes -c aes128-gcm@openssh.com)
pipe_opts=(-o ClearAllForwardings=yes -c aes128-gcm@openssh.com)
header_bytes=$((4 << 20))

log() { echo "$(date '+%F %T') $*"; }
mac() { ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "$@"; }
dsconvert() { mac "$py -I $tool/dsconvert.py $1 --stage $stage --out $out ${DSCONVERT_ARGS:-}"; }

init() {
    log "copy converter and small files"
    mac "mkdir -p $tool $stage/meta $stage/headers $stage/shards"
    tar -C "$here" -cf - dsconvert.py test_dsconvert.py | ssh "${pipe_opts[@]}" "${DS_HOST:-mac}" "tar -C $tool -xf -"
    tar -C "$src" -cf - config.json tokenizer.json tokenizer_config.json chat_template.jinja \
        model.safetensors.index.json inference/config.json encoding/encoding.py |
        ssh "${pipe_opts[@]}" "${DS_HOST:-mac}" "tar -C $stage/meta -xf -"

    log "copy shard headers"
    local tmp
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' RETURN
    for f in "$src"/model-*.safetensors; do
        head -c "$header_bytes" "$f" >"$tmp/$(basename "$f")"
    done
    tar -C "$tmp" -cf - . | ssh "${pipe_opts[@]}" "${DS_HOST:-mac}" "tar -C $stage/headers -xf -"
}

push() {
    for shard in "$@"; do
        case "$shard" in
        model-[0-9]*-of-[0-9]*.safetensors) ;;
        *) echo "bad shard name: $shard" >&2; exit 2 ;;
        esac
        local start bytes secs
        start=$(date +%s)
        bytes=$(stat -c %s "$src/$shard")
        log "push $shard ($((bytes >> 20)) MiB)"
        tar -C "$src" -cf - "$shard" | ssh "${pipe_opts[@]}" "${DS_HOST:-mac}" "tar -C $stage/shards -xf -"
        secs=$(($(date +%s) - start))
        log "pushed $shard in ${secs}s ($(((bytes >> 20) / (secs > 0 ? secs : 1))) MiB/s)"
    done
}

run() {
    while true; do
        local need
        need=$(dsconvert next)
        if [ "$need" = DONE ]; then
            log "conversion complete"
            dsconvert prune
            return
        fi
        # shellcheck disable=SC2086 # shard names hold no spaces
        [ -z "$need" ] || push $need
        dsconvert convert
        dsconvert prune
    done
}

case "${1:-}" in
init) init ;;
push) shift; push "$@" ;;
run) run ;;
*) sed -n '2,7p' "$0"; exit 2 ;;
esac
