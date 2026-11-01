package brk

import (
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"strings"
	"testing"
	"time"

	cand "brk/cand"
	ref "brk/ref"
)

type runFn func(string, []int64) ([]int64, error)

func call(f runFn, src string, in []int64) (out string, panicked string) {
	defer func() {
		if r := recover(); r != nil {
			panicked = fmt.Sprint(r)
		}
	}()
	o, err := f(src, in)
	nilness := "nonnil"
	if o == nil {
		nilness = "nil"
	}
	return fmt.Sprintf("%s %v err=%v", nilness, o, err), ""
}

var noOp = []string{"pop", "dup", "swap", "over", "rot", "add", "sub", "mul", "div", "mod", "neg", "cmp", "read", "emit", "ret", "halt"}
var labels = []string{"a", "b", "c", "_x", "L1", "end"}
var ints = []string{"0", "1", "-1", "2", "-2", "3", "7", "-7", "+5", "-0", "9223372036854775807", "-9223372036854775808", "100"}
var junk = []string{"foo", "PUSH", "push 1 2", "1x:", ":", "a b:", "a: b", "jmp", "push", "pop 1", "pick -1", "pick x", "push 9223372036854775808", "push 1.5", "jmp nosuch", "é:", "a:b:", "pick 99999999999999999", "pick 9223372036854775807"}

func genLine(r *rand.Rand) string {
	switch p := r.Intn(100); {
	case p < 25:
		return "push " + ints[r.Intn(len(ints))]
	case p < 60:
		return noOp[r.Intn(len(noOp))]
	case p < 66:
		return fmt.Sprintf("pick %d", r.Intn(4))
	case p < 80:
		return []string{"jmp", "jz", "jnz", "call"}[r.Intn(4)] + " " + labels[r.Intn(len(labels))]
	case p < 95:
		return labels[r.Intn(len(labels))] + ":"
	case p < 97:
		return junk[r.Intn(len(junk))]
	default:
		return "; only comment"
	}
}

// Differential fuzz: all source shapes, compared with the reference.
func TestDiff(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	n, errs, oks := 0, 0, 0
	seps := []string{"\n", "\n", "\n", "\r\n", "\n\n"}
	for i := 0; i < 400000; i++ {
		var sb strings.Builder
		used := map[string]bool{}
		for k, ln := 0, r.Intn(14); k < ln; k++ {
			l := genLine(r)
			// Most programs keep labels unique so they reach the run phase.
			if strings.HasSuffix(l, ":") && used[l] && r.Intn(30) != 0 {
				continue
			}
			used[l] = true
			if r.Intn(10) == 0 {
				l = "\t " + strings.Replace(l, " ", " \t ", 1) + " ; c"
			}
			sb.WriteString(l + seps[r.Intn(len(seps))])
		}
		src := sb.String()
		in := []int64{}
		for k, ln := 0, r.Intn(4); k < ln; k++ {
			in = append(in, []int64{0, 1, -1, 5, math.MinInt64, math.MaxInt64}[r.Intn(6)])
		}
		a, ap := call(cand.Run, src, in)
		b, bp := call(ref.Run, src, in)
		n++
		if strings.Contains(a, "err=<nil>") {
			oks++
		} else {
			errs++
		}
		if a != b || ap != bp {
			t.Errorf("mismatch src=%q in=%v\ncand=%s %s\nref =%s %s", src, in, a, ap, b, bp)
		}
	}
	t.Logf("programs=%d ok=%d err=%d", n, oks, errs)
}

func TestArithEdges(t *testing.T) {
	vals := []int64{0, 1, -1, 2, -2, 3, -3, 7, -7, math.MaxInt64, math.MinInt64, math.MinInt64 + 1, math.MaxInt64 - 1}
	for _, a := range vals {
		for _, b := range vals {
			for _, op := range []string{"add", "sub", "mul", "div", "mod", "cmp"} {
				src := fmt.Sprintf("push %d\npush %d\n%s\nemit", a, b, op)
				x, e1 := cand.Run(src, nil)
				y, e2 := ref.Run(src, nil)
				if !reflect.DeepEqual(x, y) || fmt.Sprint(e1) != fmt.Sprint(e2) {
					t.Errorf("%d %s %d cand=%v %v ref=%v %v", a, op, b, x, e1, y, e2)
				}
			}
		}
	}
	out, err := cand.Run(fmt.Sprintf("push %d\npush -1\ndiv\nemit\npush %d\npush -1\nmod\nemit", int64(math.MinInt64), int64(math.MinInt64)), nil)
	t.Logf("MinInt64 div/mod -1: %v %v", out, err)
}

func TestBoundaries(t *testing.T) {
	// steps = 1 + 4k, then the tail. k=249999 gives 999997 before the tail.
	mk := func(tail string) string {
		return "read\nl:\npush 1\nsub\ndup\njnz l\n" + tail
	}
	for _, tail := range []string{"", "halt", "pop", "pop\npush 1\nemit", "pop\nhalt", "pop\npop", "pop\npush 1\nhalt", "pop\npush 1\nemit\nhalt", "pop\npush 1\nemit\npush 2\nemit"} {
		for _, k := range []int64{249999, 250000} {
			o, e := cand.Run(mk(tail), []int64{k})
			o2, e2 := ref.Run(mk(tail), []int64{k})
			t.Logf("tail=%q k=%d cand=%v %v", tail, k, o, e)
			if fmt.Sprint(o, e) != fmt.Sprint(o2, e2) {
				t.Errorf("tail=%q k=%d cand=%v %v ref=%v %v", tail, k, o, e, o2, e2)
			}
		}
	}
	// Call depth: 1024 ok, 1025 fails.
	deep := "read\ncall f\nhalt\nf:\npush 1\nsub\ndup\njz b\ncall f\nb:\nret"
	for _, n := range []int64{1024, 1025} {
		o, e := cand.Run(deep, []int64{n})
		o2, e2 := ref.Run(deep, []int64{n})
		t.Logf("depth n=%d cand=%v %v ref=%v %v", n, o, e, o2, e2)
		if fmt.Sprint(e) != fmt.Sprint(e2) {
			t.Errorf("depth mismatch")
		}
	}
}

// Spec line 29: "Tokens are separated by any run of spaces and/or tabs".
// Spec line 27: only one trailing \r is removed.
func TestWhitespaceSpec(t *testing.T) {
	cases := []struct{ name, src, want string }{
		{"formfeed", "push\f1\npush 2\nemit", `tinyvm: line 1: unknown instruction "push\f1"`},
		{"vtab", "push\v1\nemit", `tinyvm: line 1: unknown instruction "push\v1"`},
		{"nbsp", "push\u00a01\nemit", `tinyvm: line 1: unknown instruction "push\u00a01"`},
		{"nel", "push\u00851\nemit", `tinyvm: line 1: unknown instruction "push\u0085` + `1"`},
		{"double-cr", "push 1\r\r\nemit", `tinyvm: line 1: bad operand "1\r"`},
		{"inner-cr", "push\r1\nemit", `tinyvm: line 1: unknown instruction "push\r1"`},
		{"cr-only-line", "\r\r\n", `tinyvm: line 1: unknown instruction "\r"`},
	}
	for _, c := range cases {
		o, e := cand.Run(c.src, nil)
		o2, e2 := ref.Run(c.src, nil)
		t.Logf("%-12s want=%s\n   cand=%v err=%v\n   ref =%v err=%v", c.name, c.want, o, e, o2, e2)
	}
}

func TestPerf(t *testing.T) {
	src := "l:\npush 1\npop\njmp l"
	s := time.Now()
	_, err := cand.Run(src, nil)
	t.Logf("cand 1M steps: %v (%v)", time.Since(s), err)
	s = time.Now()
	_, err = ref.Run(src, nil)
	t.Logf("ref 1M steps: %v (%v)", time.Since(s), err)
	var big strings.Builder
	for i := 0; i < 500000; i++ {
		fmt.Fprintf(&big, "l%d:\npush 1\npop\n", i)
	}
	s = time.Now()
	_, err = cand.Run(big.String(), nil)
	t.Logf("cand 500k labels: %v (%v)", time.Since(s), err)
	s = time.Now()
	_, err = ref.Run(big.String(), nil)
	t.Logf("ref 500k labels: %v (%v)", time.Since(s), err)
}
