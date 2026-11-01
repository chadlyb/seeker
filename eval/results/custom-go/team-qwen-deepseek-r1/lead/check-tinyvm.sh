#!/bin/bash
# Lead's check of DeepSeek's tinyvm-interp claim. Run on the eval VM.
docker run --rm -i --network none -v "$HOME/eval/review-go/team/code/tinyvm-interp:/src:ro" custom-go/tinyvm-interp:run bash <<'IN'
export PATH=$PATH:/usr/local/go/bin; cp -r /src/. /app/; cd /app; rm -f *_test.go; grep -n '^func Run' *.go
cat > min_test.go <<'T'
package tinyvm
import ("fmt";"testing")
func TestMinDiv(t *testing.T){ for _,op:=range []string{"div","mod"}{ out,err:=Run("push -9223372036854775808\npush -1\n"+op+"\nemit\n", nil); fmt.Println(op,out,err) } }
T
go test -count=1 -v -run TestMinDiv . 2>&1 | grep -vE '^(=== |--- |PASS)' | cut -c1-120 | head -6
IN
