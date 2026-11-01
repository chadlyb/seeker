#!/bin/bash
# CLI break tests. Usage: cli_break.sh BIN. Prints exit code, stdout and stderr
# for each case, so two binaries can be compared with diff.
BIN=$1
W=$(mktemp -d)
case_() { # name, then the command line
  local name=$1; shift
  local out err rc
  out=$(mktemp); err=$(mktemp)
  timeout 20 "$@" >"$out" 2>"$err"; rc=$?
  echo "== $name"
  echo "rc=$rc"
  echo "stdout: $(od -c "$out" | head -4 | sed 's/^[0-9]* *//' | tr -s ' ' | tr '\n' ' ')"
  echo "stderr: $(sed "s#$W#W#g" "$err" | head -5)"
}

mkdir "$W/d"
printf 'a,b\n1,"x,y"\n2,"l1\nl2"\n3,"q""r"\n' > "$W/d/q.csv"
: > "$W/d/empty.csv"
printf '\n\n' > "$W/d/blank.csv"
printf 'a\n' > "$W/d/hdr.csv"
printf 'a\n1\n' > "$W/d/UP.CSV"
printf 'a\n1\n' > "$W/d/notes.txt"
mkdir "$W/d/dir.csv"
mkfifo "$W/d/pipe.csv"
ln -s q.csv "$W/d/link.csv"
ln -s dir.csv "$W/d/dirlink.csv"

case_ "no args"          "$BIN"
case_ "extra args"       "$BIN" -d "$W/d" 'from q' 'x'
case_ "flag after query" "$BIN" 'from q' -d "$W/d"
case_ "unknown flag"     "$BIN" -z 'from q'
case_ "missing dir"      "$BIN" -d "$W/nope" 'from q'
case_ "dir is file"      "$BIN" -d "$W/d/q.csv" 'from q'
case_ "usage beats dir"  "$BIN" -d "$W/nope"
case_ "quoting"          "$BIN" -d "$W/d" 'from q'
case_ "empty file"       "$BIN" -d "$W/d" 'from empty'
case_ "blank file"       "$BIN" -d "$W/d" 'from blank'
case_ "header only"      "$BIN" -d "$W/d" 'from hdr'
case_ "upper suffix"     "$BIN" -d "$W/d" 'from UP'
case_ "txt ignored"      "$BIN" -d "$W/d" 'from notes'
case_ "dir named csv"    "$BIN" -d "$W/d" 'from dir'
case_ "fifo named csv"   "$BIN" -d "$W/d" 'from pipe'
case_ "symlink to file"  "$BIN" -d "$W/d" 'from link'
case_ "symlink to dir"   "$BIN" -d "$W/d" 'from dirlink'
case_ "empty query"      "$BIN" -d "$W/d" ''
case_ "syntax error"     "$BIN" -d "$W/d" 'from q |'
case_ "type error"       "$BIN" -d "$W/d" 'from q | where a'
case_ "unknown column"   "$BIN" -d "$W/d" 'from q | keep zz'
case_ "unknown table"    "$BIN" -d "$W/d" 'from zz'
case_ "drop all rows"    "$BIN" -d "$W/d" 'from q | drop a, b'

ln -s /nonexistent "$W/d/dangling.csv"
case_ "dangling symlink" "$BIN" -d "$W/d" 'from q | take 1'
rm "$W/d/dangling.csv"

mkdir "$W/bad"
printf 'a,b\n1\n' > "$W/bad/rag.csv"
case_ "ragged csv"       "$BIN" -d "$W/bad" 'from rag'
printf 'a\n"x\n' > "$W/bad/rag.csv"
case_ "bad quote csv"    "$BIN" -d "$W/bad" 'from rag'

mkdir "$W/ok"
printf 'a\n1\n' > "$W/ok/t.csv"
echo "== write to /dev/full"
"$BIN" -d "$W/ok" 'from t' > /dev/full; echo "rc=$?"
rm -rf "$W"
