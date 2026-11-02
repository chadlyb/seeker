#!/bin/bash
# CLI edge cases. Prints exit code, stdout, stderr for each. usage: cli.sh <srcdir-in-container>
export PATH=$PATH:/usr/local/go/bin
cp -r "$1"/. /app/; cd /app
go build -o /tmp/rowql ./cmd/rowql || exit 9
R=/tmp/rowql
D=/tmp/d; rm -rf $D; mkdir -p $D/ok $D/empty $D/bad $D/badq $D/odd
printf 'a,b\n1,"x,y"\n2,"multi\nline"\n007,"q""q"\n' > $D/ok/t.csv
: > $D/empty/e.csv
printf 'a,b\n1\n' > $D/bad/v.csv
printf 'a,b\n1,"x\n' > $D/badq/q.csv
printf 'a,b\n1,2\n' > $D/odd/real.csv
mkdir $D/odd/dir.csv
ln -s $D/odd/real.csv $D/odd/link.csv
mkfifo $D/odd/pipe.csv
printf 'a\n1\n' > $D/odd/notcsv.txt
printf 'a\n1\n' > $D/odd/UP.CSV
printf 'a,b\r\n1,2\r\n' > $D/ok/crlf.csv
printf 'only,header\n' > $D/ok/hdr.csv
printf '\xef\xbb\xbfa\n1\n' > $D/ok/bom.csv
printf 'a,b\n1,\n,\n' > $D/ok/nul.csv
printf 'x\n\n1\n\n' > $D/ok/blank.csv
t() { # label, args...
  local l="$1"; shift
  timeout 10 $R "$@" >/tmp/o 2>/tmp/e; local rc=$?
  printf '%-22s rc=%s stdout=%q stderr=%q\n' "$l" "$rc" "$(cat /tmp/o)" "$(cat /tmp/e)"
}
t noargs
t onlyd -d $D/ok
t extra 'from orders' extra
t flagafter 'from t' -d $D/ok
t undefflag -z 'from orders'
t dnoval -d
t help -h
t emptyq ''
t badsyntax -d $D/ok 'from'
t unkt -d $D/ok 'from nosuch'
t unkc -d $D/ok 'from t | keep nope'
t typeerr -d $D/ok 'from t | where 1'
t default 'from orders | group customer agg n = count(), spent = sum(amount) | sort spent desc'
t quoted -d $D/ok 'from t'
t crlf -d $D/ok 'from crlf'
t hdr -d $D/ok 'from hdr'
t bom -d $D/ok 'from bom'
t blank -d $D/ok 'from blank'
t nul -d $D/ok 'from nul'
t emptycsv -d $D/empty 'from e'
t emptykeep -d $D/empty 'from e | keep a'
t emptyderive -d $D/empty 'from e | derive x = 1'
t dropall -d $D/ok 'from hdr | drop only, header'
t dropallrows -d $D/ok 'from crlf | drop a, b'
t nodir -d $D/nodir 'from t'
t notdir -d $D/ok/t.csv 'from t'
t varfields -d $D/bad 'from v'
t badquote -d $D/badq 'from q'
t badother -d $D/bad 'from nosuch'
t symlink -d $D/odd 'from link'
t fifo -d $D/odd 'from pipe'
t dircsv -d $D/odd 'from dir'
t real -d $D/odd 'from real'
t txt -d $D/odd 'from notcsv'
t upper -d $D/odd 'from UP'
