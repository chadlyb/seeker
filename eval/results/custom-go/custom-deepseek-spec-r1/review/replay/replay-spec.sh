#!/bin/bash
# Replays the agent keystrokes in fresh offline containers, saves the code, then runs the real verifier.
# A wrapper limits every go command to 60 s, because some intermediate programs hang without using CPU.
set -u
R=$HOME/eval/review-spec; mkdir -p $R/code
for t in rowql dagrun tagrle-codec logtally-cli agenda-bugfix; do
  d=$(ls -d $HOME/eval/runs/tb/custom-deepseek-spec-r1/$t/${t}__*)
  python3 -I $HOME/eval/review-go/replay.py $d/agent/trajectory.json $R/$t.sh
  rm -rf $R/code/$t; mkdir -p $R/code/$t
  timeout 1200 docker run --rm -i --network none -v $R/code/$t:/out -v $R/$t.sh:/replay.sh:ro -v $HOME/eval/custom-tasks-run/go/$t/tests:/tests:ro custom-go/$t:run bash <<IN > $R/$t.replay.log 2>&1
export PATH=\$PATH:/usr/local/go/bin GOROOT=/usr/local/go
mv /usr/local/go/bin/go /usr/local/go/bin/go.real
printf '#!/bin/sh\nexec timeout 60 /usr/local/go/bin/go.real "\$@"\n' > /usr/local/go/bin/go; chmod +x /usr/local/go/bin/go
cd /app
( ulimit -t 30; timeout 900 bash /replay.sh </dev/null ); echo REPLAY-EXIT=\$?
cp -r /app/. /out/; chmod -R a+rwX /out
mv /usr/local/go/bin/go.real /usr/local/go/bin/go
echo HIDDEN-START
timeout 300 bash /tests/test.sh 2>&1 | tail -6
IN
  echo "== $t"; grep "REPLAY-EXIT" $R/$t.replay.log; sed -n "/HIDDEN-START/,\$p" $R/$t.replay.log | tail -4 | cut -c1-200
done
echo ALLDONE
