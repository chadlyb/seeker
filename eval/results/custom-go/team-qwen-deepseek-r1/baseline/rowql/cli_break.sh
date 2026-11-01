#!/bin/bash
# Runs inside the image. $1 = candidate binary, $2 = reference binary.
C=$1; R=$2
W=$(mktemp -d); cd "$W"
mkdir d; printf 'a,b\n1,x\n2,y\n' > d/t.csv; : > d/empty.csv; printf 'a\n' > d/hdr.csv
mkdir lnk; printf 'a\n1\n' > real.txt; ln -s ../real.txt lnk/sym.csv; printf 'a\n2\n' > lnk/ok.csv
mkdir dang; ln -s /no/such dang/x.csv; printf 'a\n2\n' > dang/ok.csv
mkdir lnkd; mkdir realdir; ln -s ../realdir lnkd/x.csv; printf 'a\n2\n' > lnkd/ok.csv
mkdir fifo; mkfifo fifo/p.csv; printf 'a\n2\n' > fifo/ok.csv
mkdir dirent; mkdir dirent/sub.csv; printf 'a\n2\n' > dirent/ok.csv
mkdir bad; printf 'a,b\n1\n' > bad/t.csv
mkdir suffix; printf 'a\n1\n' > suffix/.csv; printf 'a\n1\n' > suffix/x.CSV; printf 'a\n1\n' > suffix/y.csv.bak
show() { # label args...
  label=$1; shift
  for B in "$C" "$R"; do
    n=cand; [ "$B" = "$R" ] && n=ref
    o=$(timeout 3 "$B" "$@" 2>/tmp/err); rc=$?
    printf '%-14s %-4s rc=%s stdout=%q stderr=%q\n' "$label" "$n" "$rc" "$o" "$(cat /tmp/err)"
  done
}
show drop-all -d d 'from t | drop a, b'
show none -d d 'from empty'
show none-derive -d d 'from empty | derive x = 1'
show hdr -d d 'from hdr'
show noquery -d d
show extra -d d 'from t' extra
show emptyq -d d ''
show syntax -d d 'from'
show unknown -d d 'from zz'
show baddir -d /no/such 'from t'
show badcsv -d bad 'from t'
show badflag -x 'from t'
show noflagval -d
show help -h
show symlink -d lnk 'from sym'
show symlink-ok -d lnk 'from ok'
show dangling -d dang 'from ok'
show symdir -d lnkd 'from ok'
show fifo -d fifo 'from ok'
show subdir -d dirent 'from ok'
show otherext -d suffix 'from x'
show flag-after 'from t' -d d
show quoting -d d 'from t | derive q = "a,b\"c" | keep q'
show nullline -d d 'from t | derive q = null | keep q'
