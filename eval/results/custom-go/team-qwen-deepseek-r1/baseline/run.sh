#!/bin/bash
# Runs the break tests on the VM. Usage: run.sh <task> [go test args].
# Expects its own directory copied to ~/eval/review-go/scratch-team/baseline.
# Builds a module with the candidate in cand/ and the reference in ref/.
set -u
task=$1; shift
dir=$task; [ "$task" = tinyvm-interp ] && dir=tinyvm
S=$HOME/eval/review-go/scratch-team
B=$S/build/$task
rm -rf "$B"; mkdir -p "$B/cand" "$B/ref" "$B/refapp"
cp "$S/baseline/$dir/break_test.go" "$B/"
printf 'module brk\n\ngo 1.25\n' > "$B/go.mod"
# Library files only. Package main under cmd/ stays out of the differential build.
cp ~/eval/review-go/team/code/$task/*.go "$B/cand/"
if [ "${PATCH:-}" = rowql ]; then
  # Scratch copy only. Applies the two suspected differences, so a clean
  # differential run proves nothing else differs from the reference.
  sed -i '/^func (p \*parser) parseComparison/,/^}/{s/^\tt := p.peek()/again:\n\tt := p.peek()/; s/^\t\treturn &CompareExpr{Op: op, Left: left, Right: right}, nil/\t\tleft = \&CompareExpr{Op: op, Left: left, Right: right}\n\t\tgoto again/}' "$B/cand/parser.go"
  sed -i '/^func findCol/,/^}/{s/^\tfor i, c := range cols {/\tfor i := len(cols) - 1; i >= 0; i-- {\n\t\tc := cols[i]/}' "$B/cand/rowql.go"
fi
sed "s#/app#$B/refapp#g" "$S/baseline/solve-$task.sh" | bash
cp "$B"/refapp/*.go "$B/ref/"
docker run --rm --network none -v "$B:/brk" custom-go/$task:run bash -c \
  "export PATH=\$PATH:/usr/local/go/bin && cd /brk && timeout 500 go test -count=1 -v $* . 2>&1"
