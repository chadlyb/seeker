#!/bin/bash
# Edge-case comparison of logtally vs reference. Runs inside the offline container.
export PATH=$PATH:/usr/local/go/bin
set -u
cp -r /src/. /app/; cd /app
echo "## go vet"; go vet ./... ; echo "vet rc=$?"
echo "## gofmt -l"; gofmt -l .; echo "(end gofmt)"
echo "## shipped binary vs fresh build (version info)"
go version -m /src/logtally | head -4
echo "## hidden tests"; mkdir -p /logs/verifier; timeout 300 bash /tests/test.sh 2>&1 | tail -4
find /app -name '*_test.go' -delete
go build -o /tmp/agent ./cmd/logtally || exit 1
mkdir -p /ref/cmd/logtally; cd /ref; printf 'module logtally\n\ngo 1.25\n' > go.mod
sed -n "/^cat << 'EOF' > \/app\/cmd\/logtally\/main.go/,/^EOF\$/p" /sol/solve.sh | sed '1d;$d' > cmd/logtally/main.go
go build -o /tmp/ref ./cmd/logtally || exit 1
chmod 755 /tmp/agent /tmp/ref
cd /tmp

NOBODY="setpriv --reuid=65534 --regid=65534 --clear-groups"
show() { # label, then args; runs both binaries under a timeout
  local label=$1; shift
  local pre=""
  if [ "$label" != "${label#nobody:}" ]; then pre=$NOBODY; fi
  local ao ae ac ro re rc
  ao=$(timeout 20 $pre /tmp/agent "$@" 2>/tmp/ae </dev/null; echo "rc=$?"); ae=$(head -c 400 /tmp/ae)
  ro=$(timeout 20 $pre /tmp/ref "$@" 2>/tmp/re </dev/null; echo "rc=$?"); re=$(head -c 400 /tmp/re)
  if [ "$ao" == "$ro" ] && [ "$ae" == "$re" ]; then m=SAME; else m=DIFF; fi
  echo "[$m] $label"
  echo "   agent: $(printf %q "$ao") stderr=$(printf %q "$ae")"
  [ $m == DIFF ] && echo "   ref:   $(printf %q "$ro") stderr=$(printf %q "$re")"
  return 0
}
L='2025-01-01T00:00:00Z INFO svc: msg'
fresh() { rm -rf /tmp/t; mkdir -p /tmp/t; chmod 755 /tmp/t; }

echo "## sample"; show sample /app/data/sample

echo "## symlinks"
fresh; mkdir /tmp/t/real; echo "$L" > /tmp/t/real/a.log; ln -s /tmp/t/real /tmp/t/rootlink
show "DIR is a symlink to a directory" /tmp/t/rootlink
show "DIR is a symlink, trailing slash" /tmp/t/rootlink/
fresh; echo "$L" > /tmp/t/a.log; mkdir /tmp/o 2>/dev/null; echo "$L" > /tmp/o/o.log; ln -s /tmp/o/o.log /tmp/t/l.log; ln -s /nonexistent /tmp/t/dangling.log; ln -s /tmp/o /tmp/t/dirlink.log; ln -s /tmp/t /tmp/t/loop
show "symlinks in tree: to file, dangling, to dir, loop" /tmp/t

echo "## special files and hangs"
fresh; mkfifo /tmp/t/pipe.log; echo "$L" > /tmp/t/a.log
show "FIFO named .log" /tmp/t
fresh; mkfifo /tmp/t/f; show "DIR is a FIFO" /tmp/t/f
fresh; mkdir /tmp/t/dir.log; echo "$L" > /tmp/t/dir.log/inner.log; echo "$L" > /tmp/t/dir.log/inner.txt
show "directory named dir.log" /tmp/t
fresh; ln -s /dev/zero /tmp/t/zero.log; show "symlink to /dev/zero" /tmp/t

echo "## empty, end of file"
fresh; : > /tmp/t/e.log; show "empty file" /tmp/t
fresh; printf '\n\n\n' > /tmp/t/e.log; show "only newlines" /tmp/t
fresh; printf '   \t \r\n\r\n\r' > /tmp/t/e.log; show "only whitespace and CR" /tmp/t
fresh; printf '%s' "$L" > /tmp/t/e.log; show "no final newline" /tmp/t
fresh; printf '%s\r' "$L" > /tmp/t/e.log; show "final CR no newline" /tmp/t
fresh; printf 'garbage' > /tmp/t/e.log; show "malformed no final newline" /tmp/t
fresh; printf '2025-01-01T00:00:00Z INFO svc:\r\n' > /tmp/t/e.log; show "CRLF after colon" /tmp/t
fresh; printf '2025-01-01T00:00:00Z INFO svc:\r\r\n' > /tmp/t/e.log; show "two CRs after colon (spec: one removed, so malformed)" /tmp/t
fresh; printf '2025-01-01T00:00:00Z INFO svc:\r\r' > /tmp/t/e.log; show "two CRs after colon, no newline" /tmp/t
fresh; printf '%s\n\x00\n' "$L" > /tmp/t/e.log; show "NUL line" /tmp/t

echo "## long lines (all well-formed)"
for n in 65536 70000 1048575 1048576 1048577 2097152 16777216 20000000; do
  fresh; { printf '%s' "2025-01-01T00:00:00Z INFO svc: "; head -c $((n-31)) /dev/zero | tr '\0' x; printf '\n%s\n' "$L"; } > /tmp/t/big.log
  show "line of $n bytes then a short line" /tmp/t
done

echo "## permissions (run as uid 65534)"
fresh; echo "$L" > /tmp/t/a.log; echo "$L" > /tmp/t/secret.log; chmod 000 /tmp/t/secret.log
show "nobody: unreadable .log file" /tmp/t
fresh; echo "$L" > /tmp/t/a.txt; chmod 000 /tmp/t/a.txt; echo "$L" > /tmp/t/b.log
show "nobody: unreadable non-log file" /tmp/t
fresh; echo "$L" > /tmp/t/a.log; mkdir /tmp/t/locked; echo "$L" > /tmp/t/locked/x.log; chmod 000 /tmp/t/locked
show "nobody: unreadable subdirectory" /tmp/t
chmod 755 /tmp/t/locked
fresh; mkdir /tmp/t/r; echo "$L" > /tmp/t/r/x.log; chmod 000 /tmp/t/r
show "nobody: unreadable DIR itself" /tmp/t/r
chmod 755 /tmp/t/r

echo "## flags"
fresh; printf '%s\n%s\n%s\n' "$L" "$L" '2025-01-01T00:00:00Z ERROR b: x' > /tmp/t/a.log
show "no args"
show "extra arg" /tmp/t extra
show "flag after DIR" /tmp/t -min 2
show "-min 2" -min 2 /tmp/t
show "--min=2" --min=2 /tmp/t
show "-min 0" -min 0 /tmp/t
show "-min -1" -min -1 /tmp/t
show "-min 99" -min 99 /tmp/t
show "-top 0" -top 0 /tmp/t
show "-top -1" -top -1 /tmp/t
show "-top 1" -top 1 /tmp/t
show "-min abc" -min abc /tmp/t
show "-top 1.5" -top 1.5 /tmp/t
show "-bogus" -bogus /tmp/t
show "-h" -h
show "-- DIR" -- /tmp/t
show "empty DIR arg" ""
show "missing DIR" /tmp/t/nope
show "file as DIR" /tmp/t/a.log
show "relative path" ./t
ao=$(timeout 10 /tmp/agent /tmp/t 2>&1 >/dev/full; echo "rc=$?"); ro=$(timeout 10 /tmp/ref /tmp/t 2>&1 >/dev/full; echo "rc=$?"); echo "stdout=/dev/full: agent $ao / ref $ro"

echo "## line grammar"
i=0
while IFS= read -r line; do
  i=$((i+1)); fresh; printf "$line\n" > /tmp/t/x.log
  echo "   input: $line"; show "grammar $i" /tmp/t
done <<'EOF'
2025-01-01t00:00:00z INFO a: lower t and z
2025-01-01T00:00:00.5Z INFO a: fractional
2025-01-01T00:00:00+02:00 INFO a: offset
2025-13-01T00:00:00Z INFO a: bad month
2025-02-30T00:00:00Z INFO a: bad day
2025-01-01T24:00:00Z INFO a: hour 24
2025-01-01T00:00:60Z INFO a: leap sec
 2025-01-01T00:00:00Z INFO a: leading space
2025-01-01T00:00:00Z\tINFO a: tab sep
2025-01-01T00:00:00Z INFO a:\tmsg
2025-01-01T00:00:00Z INFO a:: double colon
2025-01-01T00:00:00Z INFO :: colon only
2025-01-01T00:00:00Z INFO a.b_c-d: all charset
2025-01-01T00:00:00Z INFO ...: dots
2025-01-01T00:00:00Z INFO café: nonascii
2025-01-01T00:00:00Z INFO \xff: invalid utf8
2025-01-01T00:00:00Z INFO a:\xff
2025-01-01T00:00:00Z INFO a:  two spaces
2025-01-01T00:00:00Z INFO a:
2025-01-01T00:00:00Z INFO a:
2025-01-01T00:00:00Z INFO
2025-01-01T00:00:00Z
\xef\xbb\xbf2025-01-01T00:00:00Z INFO a: BOM
\xc2\xa0
\xe3\x80\x80
\x0c
\x0b \x0b
\xe2\x80\x8b
EOF

echo "## names"
fresh; for f in .log a.log.bak a.LOG alog 'sp ace.log' 'x.log ' 'a.Log'; do echo "$L" > "/tmp/t/$f"; done; show "file name matching" /tmp/t

echo "## random differential"
cat > /tmp/gen.py 2>/dev/null <<'EOF'
EOF
fails=0; RANDOM=42
parts=('2025-01-01T00:00:00Z' '2025-01-01T00:00:00+02:00' 'bad' '' 'INFO' 'WARN' 'ERROR' 'DEBUG' 'FATAL' 'a:' 'b.c:' 'x-1:' ':' 'a' 'a!:' 'msg' 'a:b:')
for it in $(seq 1 300); do
  fresh; mkdir -p /tmp/t/s/u
  for f in a.log s/b.log s/u/c.log s/d.txt; do
    for l in $(seq 1 $((RANDOM%15))); do
      if ((RANDOM%3)); then
        printf '%s %s %s %s' "2025-01-01T00:00:00Z" "${parts[$((4+RANDOM%5))]}" "${parts[$((9+RANDOM%8))]}" "${parts[$((RANDOM%17))]}"
      else
        printf '%s %s %s' "${parts[$((RANDOM%17))]}" "${parts[$((RANDOM%17))]}" "${parts[$((RANDOM%17))]}"
      fi
      case $((RANDOM%5)) in 0) printf '\r\n';; 1) printf '\n\n';; *) printf '\n';; esac
    done > /tmp/t/$f
  done
  args=(); ((RANDOM%2)) && args+=(-min $((RANDOM%4))); ((RANDOM%2)) && args+=(-top $((RANDOM%4)))
  a=$(/tmp/agent "${args[@]}" /tmp/t 2>&1; echo "rc=$?"); r=$(/tmp/ref "${args[@]}" /tmp/t 2>&1; echo "rc=$?")
  [ "$a" == "$r" ] || { fails=$((fails+1)); echo "MISMATCH it=$it"; }
done
echo "random trees: 300 runs, mismatches=$fails"

echo "## scale"
fresh; for k in 1 2 3 4; do seq 1 500000 | sed "s/^/2025-01-01T00:00:00Z INFO c$k: /" > /tmp/t/$k.log; done
( time timeout 60 /tmp/agent /tmp/t ) 2>&1 | grep -vE '^$|user|sys'
( time timeout 60 /tmp/ref /tmp/t ) 2>&1 | grep -E 'real'
