#!/bin/bash
# Runs inside the custom-go/rowql:run container with no network.
# /src = model code (read only), /scratch = break tests, hidden tests, reference.
export PATH=$PATH:/usr/local/go/bin
set -u
S=/scratch

# Reference, in its own module copy. solve.sh writes to /app, so run it first.
cp -r /src/go.mod /src/data /app/ 2>/dev/null
bash $S/solve.sh
rm -rf /ref && cp -r /app /ref
rm -f /app/rowql.go /app/cmd/rowql/main.go

# Model code.
cp -r /src/. /app/
cd /app

echo "##### build, vet, gofmt"
go version
go build ./... && echo build ok
go vet ./... && echo vet ok
echo "gofmt -l: [$(gofmt -l .)]"
go build -o /tmp/model ./cmd/rowql
(cd /ref && go build -o /tmp/ref ./cmd/rowql)

echo "##### hidden tests, model"
cp $S/hidden/rowql_test.go /app/rowql_test.go
cp $S/hidden/cli_test.go /app/cmd/rowql/cli_test.go
go test -race -count=1 ./... 2>&1 | tail -15
rm -f /app/rowql_test.go /app/cmd/rowql/cli_test.go

echo "##### break tests, model"
cp $S/break_test.go /app/break_test.go
go test -count=1 -timeout 280s -v . 2>&1 | grep -Ev '^=== (RUN|PAUSE|CONT)' | tail -60

echo "##### break tests, race, model (no timing)"
go test -race -count=1 -timeout 120s -run 'Concurrent|Aliasing|Mutated' . 2>&1 | tail -5

echo "##### break tests, reference"
cp $S/break_test.go /ref/break_test.go
(cd /ref && go test -count=1 -timeout 120s -v . 2>&1 | grep -Ev '^=== (RUN|PAUSE|CONT)' | tail -40)

echo "##### CLI, model vs reference diff"
bash $S/cli_break.sh /tmp/model > /tmp/cli_model.txt 2>&1
bash $S/cli_break.sh /tmp/ref   > /tmp/cli_ref.txt 2>&1
cat /tmp/cli_model.txt
echo "----- diff (model < > ref)"
diff /tmp/cli_model.txt /tmp/cli_ref.txt

echo "##### deep nesting"
mkdir -p /app/cmd/deep /ref/cmd/deep
cp $S/deep_main.go /app/cmd/deep/main.go
cp $S/deep_main.go /ref/cmd/deep/main.go
go build -o /tmp/deep_model ./cmd/deep
(cd /ref && go build -o /tmp/deep_ref ./cmd/deep)
for n in 10000 1000000 5000000; do
  for b in model ref; do
    echo "--- $b n=$n"
    /tmp/deep_$b $n 2>&1 | head -2 | cut -c1-120
    echo "rc=${PIPESTATUS[0]}"
  done
done

echo "##### CLI sort at scale"
mkdir -p /tmp/big
{ echo a; seq 200000 -1 1; } > /tmp/big/rev.csv
for b in ref model; do
  echo "--- $b 200k reversed, timeout 120s"
  s=$(date +%s.%N)
  timeout 120 /tmp/$b -d /tmp/big 'from rev | sort a | take 1'; rc=$?
  e=$(date +%s.%N)
  echo "rc=$rc elapsed=$(echo "$e - $s" | bc 2>/dev/null || awk "BEGIN{print $e-$s}")"
done
