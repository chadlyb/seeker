#!/bin/sh
# Download the approved SWE-bench leaderboard per-task results (see PINS.md) at a pinned commit, and verify
# each file against the git blob hash GitHub lists for it at that commit.
#
#   fetch-leaderboard.sh
set -eu
REF=92c5a4f1cfe7a81345db140f055dc57b535b2f58
OUT=$HOME/eval/data/leaderboard-${REF%"${REF#????????}"}
API=https://api.github.com/repos/SWE-bench/experiments/contents/evaluation/verified
RAW=https://raw.githubusercontent.com/SWE-bench/experiments/$REF/evaluation/verified
ENTRIES="20260217_mini-v2.0.0_claude-4-5-haiku-high 20260217_mini-v2.0.0_claude-4-5-opus-high
20260217_mini-v2.0.0_claude-4-5-sonnet-high 20260217_mini-v2.0.0_claude-4-6-opus
20260217_mini-v2.0.0_deepseek-3-2-high 20260217_mini-v2.0.0_gemini-3-flash-high 20260217_mini-v2.0.0_glm-5-high
20260217_mini-v2.0.0_gpt-5-2-high 20260217_mini-v2.0.0_gpt-5-mini 20260217_mini-v2.0.0_kimi-k2-5-high
20260217_mini-v2.0.0_minimax-2-5-high 20260219_mini-v2.0.0_gpt-5-2-codex 20260226_mini-v2.0.0_gemini-3-pro-high
20260901_mini-v2.4.2_gemini-3-5-flash"
mkdir -p "$OUT"
: > "$OUT/SHA256SUMS"
for e in $ENTRIES; do
    mkdir -p "$OUT/$e"
    curl -fsS "$API/$e?ref=$REF" -o "$OUT/$e/.listing.json"
    # some entries publish no per-task results; those can't be compared task by task, so skip them
    if ! grep -q '"name": *"per_instance_details.json"' "$OUT/$e/.listing.json"; then
        echo "[skip] $e: no per_instance_details.json at this commit"; rm -r "${OUT:?}/$e"; continue
    fi
    for f in per_instance_details.json metadata.yaml; do
        want=$(python3 -I -c 'import json,sys; print(next(x["sha"] for x in json.load(open(sys.argv[1])) if x["name"]==sys.argv[2]))' "$OUT/$e/.listing.json" "$f")
        curl -fsS "$RAW/$e/$f" -o "$OUT/$e/$f"
        got=$(git hash-object "$OUT/$e/$f")
        if [ "$got" != "$want" ]; then echo "[MISMATCH] $e/$f: blob $got, expected $want"; exit 1; fi
        (cd "$OUT" && sha256sum "$e/$f" >> SHA256SUMS)
        echo "[ok] $e/$f  blob $got  $(wc -c < "$OUT/$e/$f") bytes"
    done
    rm "$OUT/$e/.listing.json"
done
echo "$(grep -c . "$OUT/SHA256SUMS") files verified in $OUT"
