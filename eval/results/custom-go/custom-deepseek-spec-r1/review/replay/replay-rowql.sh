#!/bin/bash
# Reruns the rowql replay with literal tabs removed. The agent typed through tmux, where bash ate the tabs,
# and one of its Python edits matched text that had no tabs.
set -u
R=$HOME/eval/review-spec; t=rowql
tr -d '\t' < $R/$t.sh > $R/$t.notabs.sh
rm -rf $R/code/$t; mkdir -p $R/code/$t
timeout 1200 docker run --rm -i --network none -v $R/code/$t:/out -v $R/$t.notabs.sh:/replay.sh:ro -v $HOME/eval/custom-tasks-run/go/$t/tests:/tests:ro custom-go/$t:run bash <<IN > $R/$t.replay.log 2>&1
export GOROOT=/usr/local/go PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
mv /usr/local/go/bin/go /usr/local/go/bin/go.real
printf '#!/bin/sh\nexec timeout 60 /usr/local/go/bin/go.real "\$@"\n' > /usr/local/go/bin/go; chmod +x /usr/local/go/bin/go
cd /app
( ulimit -t 30; timeout 900 bash /replay.sh </dev/null ); echo REPLAY-EXIT=\$?
cp -r /app/. /out/; chmod -R a+rwX /out
mv /usr/local/go/bin/go.real /usr/local/go/bin/go
export PATH=$PATH:/usr/local/go/bin; echo GOFMT-L; gofmt -l . ; echo HIDDEN-START
export PATH=$PATH:/usr/local/go/bin; timeout 300 bash /tests/test.sh 2>&1 | tail -6
IN
grep "REPLAY-EXIT" $R/$t.replay.log; sed -n "/GOFMT-L/,\$p" $R/$t.replay.log | cut -c1-200; wc -l $R/code/$t/rowql.go $R/code/$t/cmd/rowql/main.go
