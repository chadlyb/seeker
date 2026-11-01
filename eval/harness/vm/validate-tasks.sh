#!/bin/sh
# Check custom Harbor-format tasks before any model sees them: the hidden tests must FAIL on the untouched
# starter (reward 0) and PASS after the reference solution (reward 1). Each run is a fresh container with no
# network and 2 CPUs, so a benchmark running alongside isn't starved.
#
#   validate-tasks.sh <tasks dir> [<task> ...]      # default: every task in the dir
set -u
DIR=$1; shift
TASKS=${*:-$(cd "$DIR" && for d in */; do [ -f "$d/task.toml" ] && echo "${d%/}"; done)}
OUT=$HOME/eval/custom-validate
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock
docker volume create custom-go-cache >/dev/null   # Go build cache shared across runs (only speeds up compiling)

run() {  # <task> <mode> <command>
    t=$1; mode=$2; cmd=$3; logs=$OUT/$t/$mode
    rm -rf "$logs"; mkdir -p "$logs"
    timeout 1200 docker run --rm --network none --cpus 2 --memory 4g \
        -v "$DIR/$t/tests:/tests:ro" -v "$DIR/$t/solution:/solution:ro" -v "$logs:/logs/verifier" \
        -v custom-go-cache:/root/.cache/go-build "custom-go/$t:validate" bash -c "$cmd" > "$logs/run.log" 2>&1
    reward=$(cat "$logs/reward.txt" 2>/dev/null || echo "none")
    passed=$(grep -o 'PASSED [0-9]*/[0-9]*' "$logs/run.log" | tail -1)
    echo "$reward|${passed:-no PASSED line}"
}

printf '%-18s %-26s %-26s %s\n' TASK "STARTER (want 0)" "REFERENCE (want 1)" VERDICT
for t in $TASKS; do
    # Send the context as a full tar stream: BuildKit's incremental context sync once reused another task's
    # same-size, same-mtime go.mod, so the image held the wrong module
    if ! tar -C "$DIR/$t/environment" -cf - . | docker build -q --no-cache --network none -t "custom-go/$t:validate" - > "$OUT.build-$t.log" 2>&1; then
        printf '%-18s %s\n' "$t" "BUILD FAILED (see $OUT.build-$t.log)"; continue
    fi
    s=$(run "$t" starter "bash /tests/test.sh")
    r=$(run "$t" reference "bash /solution/solve.sh && bash /tests/test.sh")
    v=OK; [ "${s%%|*}" = 0 ] || v="BAD-STARTER"; [ "${r%%|*}" = 1 ] || v="$v BAD-REFERENCE"
    printf '%-18s %-26s %-26s %s\n' "$t" "${s%%|*} ${s#*|}" "${r%%|*} ${r#*|}" "$v"
done
