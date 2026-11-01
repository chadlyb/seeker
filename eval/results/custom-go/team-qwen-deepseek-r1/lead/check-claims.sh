#!/bin/bash
# Lead's check of DeepSeek's claims, on Qwen's code and on the reference solution. Run on the eval VM.
cd ~/eval/review-go/team
check_rowql() {
docker run --rm -i --network none -v "$1:/src:ro" custom-go/rowql:run bash <<'IN'
export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app; [ -x /src/setup.sh ] && bash /src/setup.sh; go build -o /tmp/rq ./cmd/rowql || exit 1
q() { printf '%s => ' "$1"; timeout 5 /tmp/rq -d /app/data "$1" 2>&1 | tr '\n' '|' | cut -c1-110; echo " rc=${PIPESTATUS[0]}"; }
q 'from orders | take 99999999999999999999 | keep customer | take 1'
q 'from orders | take 5.0 | keep customer | take 1'
q 'from orders | where 1 = 1 = 1'
q 'from orders | where amount < 100 = true | keep customer | take 1'
IN
}
echo "=== rowql, Qwen"; check_rowql "$HOME/eval/review-go/team/code/rowql"
mkdir -p ref-rowql; docker run --rm -i --network none -v "$HOME/eval/custom-tasks-run/go/rowql/solution:/s:ro" -v "$PWD/ref-rowql:/out" custom-go/rowql:run bash -c 'bash /s/solve.sh >/dev/null 2>&1; cp -r /app/. /out/; chmod -R a+rwX /out'
echo "=== rowql, reference"; check_rowql "$PWD/ref-rowql"
docker run --rm -i --network none -v "$HOME/eval/review-go/team/code/tinyvm-interp:/src:ro" custom-go/tinyvm-interp:run bash <<'IN'
export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app
cat > min_test.go <<'T'
package tinyvm
import ("fmt";"testing")
func TestMinDiv(t *testing.T){ for _,op:=range []string{"div","mod"}{ out,err:=Run("push -9223372036854775808\npush -1\n"+op+"\nemit\n"); fmt.Println(op,out,err) } }
T
echo "=== tinyvm MinInt64 / -1"; go test -count=1 -v -run TestMinDiv . 2>&1 | grep -vE '^(=== |--- |PASS)' | cut -c1-120 | head -6
IN
