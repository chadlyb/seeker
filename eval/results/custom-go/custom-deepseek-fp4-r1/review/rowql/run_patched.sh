#!/bin/bash
# Runs inside the container. Measures the model's hidden test count, then applies
# the two smallest fixes to a throwaway copy and reruns hidden and break tests.
export PATH=$PATH:/usr/local/go/bin
S=/scratch
cp -r /src/. /app/
cd /app
cp $S/hidden/rowql_test.go /app/rowql_test.go
cp $S/hidden/cli_test.go /app/cmd/rowql/cli_test.go
count() { go test -race -count=1 -json ./... > /tmp/h.json 2>&1
  echo "pass=$(grep -c '"Action":"pass".*"Test":"' /tmp/h.json) fail=$(grep -c '"Action":"fail".*"Test":"' /tmp/h.json)"; }
echo "##### hidden, as submitted"; count

sed -i '358s/boolValue(false)/boolValue(true)/' rowql.go
sed -i '1265a\		if best.kind != kindNumber \&\& best.kind != kindText {\n\t\t\treturn value{}, ErrType\n\t\t}' rowql.go
sed -n '356,359p;1265,1269p' rowql.go
echo "##### hidden, with two fixes"; count

rm -f rowql_test.go cmd/rowql/cli_test.go
cp $S/break_test.go .
echo "##### break tests, with two fixes"
go test -count=1 -timeout 120s -v -run 'Not|MinMax|Drop|Nul|Huge|NilTable|Cell|Stages' . 2>&1 | grep -Ev '^=== ' | cut -c1-200
