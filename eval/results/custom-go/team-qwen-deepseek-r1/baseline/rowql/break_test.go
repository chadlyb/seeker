package brk

import (
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"strings"
	"testing"
	"time"

	cand "brk/cand"
	ref "brk/ref"
)

type out struct {
	Cols  []string
	Rows  [][]string
	Class string
	Pan   string
}

func classC(err error) string {
	if err == nil {
		return "ok"
	}
	s := []string{}
	if errors.Is(err, cand.ErrSyntax) {
		s = append(s, "syntax")
	}
	if errors.Is(err, cand.ErrType) {
		s = append(s, "type")
	}
	if errors.Is(err, cand.ErrUnknownColumn) {
		s = append(s, "col")
	}
	if errors.Is(err, cand.ErrUnknownTable) {
		s = append(s, "table")
	}
	return strings.Join(s, "+")
}

func classR(err error) string {
	if err == nil {
		return "ok"
	}
	s := []string{}
	if errors.Is(err, ref.ErrSyntax) {
		s = append(s, "syntax")
	}
	if errors.Is(err, ref.ErrType) {
		s = append(s, "type")
	}
	if errors.Is(err, ref.ErrUnknownColumn) {
		s = append(s, "col")
	}
	if errors.Is(err, ref.ErrUnknownTable) {
		s = append(s, "table")
	}
	return strings.Join(s, "+")
}

var cols = []string{"id", "n", "t", "b", "m", "e"}
var rowsSrc = [][]string{
	{"1", "1.50", "ada", "true", "x", ""},
	{"2", "007", "bob", "false", "1", ""},
	{"3", "-3.0", "", "", "true", ""},
	{"4", "", "cyd", "true", "", ""},
	{"5", "0", "Ada", "false", "2.5", ""},
	{"6", "1.5", "ada", "true", "x", ""},
	{"7", "2", "a\"b", "", "y z", ""},
	{"8", "-0", "bob", "true", "-0", ""},
}

func cp(r [][]string) [][]string {
	o := [][]string{}
	for _, x := range r {
		o = append(o, append([]string{}, x...))
	}
	return o
}

func tablesC() map[string]*cand.Table {
	return map[string]*cand.Table{
		"o":     {Columns: append([]string{}, cols...), Rows: cp(rowsSrc)},
		"empty": {Columns: []string{"a", "b"}, Rows: [][]string{}},
		"from":  {Columns: []string{"order date", "from"}, Rows: [][]string{{"1", "x"}, {"", "y"}}},
		"none":  {Columns: []string{}, Rows: [][]string{}},
	}
}

func tablesR() map[string]*ref.Table {
	return map[string]*ref.Table{
		"o":     {Columns: append([]string{}, cols...), Rows: cp(rowsSrc)},
		"empty": {Columns: []string{"a", "b"}, Rows: [][]string{}},
		"from":  {Columns: []string{"order date", "from"}, Rows: [][]string{{"1", "x"}, {"", "y"}}},
		"none":  {Columns: []string{}, Rows: [][]string{}},
	}
}

func runC(q string) (o out) {
	defer func() {
		if r := recover(); r != nil {
			o.Pan = fmt.Sprint(r)
		}
	}()
	t, err := cand.Run(q, tablesC())
	o.Class = classC(err)
	if t != nil {
		o.Cols, o.Rows = t.Columns, t.Rows
		if err != nil {
			o.Class += "+nonnil-table"
		}
	} else if err == nil {
		o.Class = "nil-table"
	}
	return
}

func runR(q string) (o out) {
	defer func() {
		if r := recover(); r != nil {
			o.Pan = fmt.Sprint(r)
		}
	}()
	t, err := ref.Run(q, tablesR())
	o.Class = classR(err)
	if t != nil {
		o.Cols, o.Rows = t.Columns, t.Rows
	}
	return
}

type gen struct {
	r     *rand.Rand
	chain bool
	cols  []string
}

func (g *gen) col() string {
	if len(g.cols) == 0 || g.r.Intn(60) == 0 {
		return "nosuch"
	}
	return g.nm(g.cols[g.r.Intn(len(g.cols))])
}

func (g *gen) nm(n string) string {
	if !isIdent(n) || g.r.Intn(8) == 0 {
		return "[" + n + "]"
	}
	return n
}

func isIdent(n string) bool {
	switch n {
	case "from", "where", "keep", "drop", "derive", "sort", "asc", "desc", "take", "skip", "group", "agg", "count", "sum", "avg", "min", "max", "and", "or", "not", "true", "false", "null":
		return false
	}
	return !strings.Contains(n, " ") && n != ""
}

func (g *gen) num(d int) string {
	if d <= 0 || g.r.Intn(3) == 0 {
		return []string{"0", "1", "2", "2.5", "007", "1.50", "10", "n", "id", "n", "id", "null"}[g.r.Intn(12)]
	}
	switch g.r.Intn(6) {
	case 0:
		return "- " + g.num(d-1)
	case 1:
		return "( " + g.num(d-1) + " )"
	}
	return g.num(d-1) + " " + []string{"+", "-", "*", "/", "%"}[g.r.Intn(5)] + " " + g.num(d-1)
}

func (g *gen) txt() string {
	return []string{"t", "t", "\"ada\"", "\"\"", "\"a\\\"b\"", "\"a\\\\\"", "null", "m"}[g.r.Intn(8)]
}

func (g *gen) boolE(d int) string {
	if d <= 0 {
		return []string{"b", "true", "false", "null"}[g.r.Intn(4)]
	}
	switch g.r.Intn(9) {
	case 0:
		return g.boolE(d-1) + " and " + g.boolE(d-1)
	case 1:
		return g.boolE(d-1) + " or " + g.boolE(d-1)
	case 2:
		return "not " + g.boolE(d-1)
	case 3:
		return "( " + g.boolE(d-1) + " )"
	case 4, 5:
		return g.num(d-1) + " " + cmpOp(g.r) + " " + g.num(d-1)
	case 6:
		return g.txt() + " " + cmpOp(g.r) + " " + g.txt()
	case 7:
		if g.chain {
			return g.num(d-1) + " " + cmpOp(g.r) + " " + g.num(d-1) + " = " + g.boolE(0)
		}
		return g.txt() + " ~ " + g.txt()
	}
	return g.boolE(0) + " " + cmpOp(g.r) + " " + g.boolE(0)
}

func cmpOp(r *rand.Rand) string {
	return []string{"=", "!=", "<", "<=", ">", ">="}[r.Intn(6)]
}

func (g *gen) anyE(d int) string {
	switch g.r.Intn(4) {
	case 0:
		return g.num(d)
	case 1:
		return g.txt()
	case 2:
		return g.boolE(d)
	}
	return g.col()
}

func (g *gen) has(c string) bool {
	for _, x := range g.cols {
		if x == c {
			return true
		}
	}
	return false
}

func (g *gen) stage() string {
	switch g.r.Intn(9) {
	case 0, 1:
		return "where " + g.boolE(2)
	case 2:
		n := 1 + g.r.Intn(3)
		seen := map[string]bool{}
		var l, raw []string
		for i := 0; i < n && len(g.cols) > 0; i++ {
			c := g.cols[g.r.Intn(len(g.cols))]
			if !seen[c] {
				seen[c] = true
				l = append(l, g.nm(c))
				raw = append(raw, c)
			}
		}
		if len(l) == 0 {
			return "keep nosuch"
		}
		g.cols = raw
		return "keep " + strings.Join(l, " , ")
	case 3:
		if len(g.cols) == 0 {
			return "take 1"
		}
		c := g.cols[g.r.Intn(len(g.cols))]
		nn := []string{}
		for _, x := range g.cols {
			if x != c {
				nn = append(nn, x)
			}
		}
		g.cols = nn
		return "drop " + g.nm(c)
	case 4:
		names := []string{"d1", "d2", "n", "[x y]", "t"}
		k := 1 + g.r.Intn(2)
		var parts []string
		for i := 0; i < k; i++ {
			nm := names[g.r.Intn(len(names))]
			parts = append(parts, nm+" = "+g.anyE(2))
			raw := strings.Trim(nm, "[]")
			if !g.has(raw) {
				g.cols = append(append([]string{}, g.cols...), raw)
			}
		}
		return "derive " + strings.Join(parts, " , ")
	case 5:
		k := 1 + g.r.Intn(3)
		var parts []string
		for i := 0; i < k; i++ {
			parts = append(parts, g.col()+[]string{"", " asc", " desc"}[g.r.Intn(3)])
		}
		return "sort " + strings.Join(parts, " , ")
	case 6:
		return "take " + fmt.Sprint(g.r.Intn(10))
	case 7:
		return "skip " + fmt.Sprint(g.r.Intn(10))
	}
	if len(g.cols) == 0 {
		return "take 2"
	}
	c := g.cols[g.r.Intn(len(g.cols))]
	c2 := g.cols[g.r.Intn(len(g.cols))]
	gl := g.nm(c)
	raw := []string{c}
	if g.r.Intn(2) == 0 && c2 != c {
		gl += " , " + g.nm(c2)
		raw = append(raw, c2)
	}
	aggs := []string{"cnt = count ( )", "c2 = count ( " + g.anyE(1) + " )", "s = sum ( " + g.num(1) + " )", "av = avg ( " + g.num(1) + " )", "mi = min ( " + g.anyE(1) + " )", "ma = max ( " + g.anyE(1) + " )"}
	a := aggs[g.r.Intn(len(aggs))]
	b := aggs[g.r.Intn(len(aggs))]
	sel := a
	raw2 := strings.Fields(a)[0]
	raw = append(raw, raw2)
	if strings.Fields(b)[0] != raw2 && g.r.Intn(2) == 0 {
		sel += " , " + b
		raw = append(raw, strings.Fields(b)[0])
	}
	g.cols = raw
	return "group " + gl + " agg " + sel
}

func (g *gen) query() string {
	g.cols = cols
	t := "o"
	switch g.r.Intn(12) {
	case 0:
		t, g.cols = "empty", []string{"a", "b"}
	case 1:
		t, g.cols = "[from]", []string{"order date", "from"}
	case 2:
		t, g.cols = "none", nil
	}
	parts := []string{"from " + t}
	for i, n := 0, g.r.Intn(5); i < n; i++ {
		parts = append(parts, g.stage())
	}
	return strings.Join(parts, " | ")
}

var junkToks = []string{"|", ",", "(", ")", "=", "!=", "<", ">=", "~", "+", "-", "*", "/", "%", "from", "where", "keep", "take", "agg", "count", "asc", "not", "true", "null", "x", "[x]", "[]", "[", "]", "\"s\"", "\"", "\"\\n\"", "1", "1.5", "1.", ".5", "-1", "!", "&", "'", "\n", "\t", "foo(", "sum"}

func mutate(r *rand.Rand, q string) string {
	toks := strings.Fields(q)
	if len(toks) == 0 {
		return q
	}
	for k, n := 0, 1+r.Intn(2); k < n; k++ {
		if len(toks) == 0 {
			return ""
		}
		i := r.Intn(len(toks))
		switch r.Intn(3) {
		case 0:
			toks[i] = junkToks[r.Intn(len(junkToks))]
		case 1:
			toks = append(toks[:i], toks[i+1:]...)
		case 2:
			toks = append(toks[:i], append([]string{junkToks[r.Intn(len(junkToks))]}, toks[i:]...)...)
		}
	}
	return strings.Join(toks, " ")
}

func diff(t *testing.T, name string, n int, seed int64, chain, mut bool) {
	r := rand.New(rand.NewSource(seed))
	g := &gen{r: r, chain: chain}
	buckets := map[string]int{}
	samples := map[string][]string{}
	stats := map[string]int{}
	for i := 0; i < n; i++ {
		q := g.query()
		if mut {
			q = mutate(r, q)
		}
		a, b := runC(q), runR(q)
		stats[b.Class]++
		if !reflect.DeepEqual(a, b) {
			k := fmt.Sprintf("cand=%s/%s ref=%s/%s", a.Class, trunc(a.Pan), b.Class, trunc(b.Pan))
			if a.Class == "ok" && b.Class == "ok" {
				k = "both-ok-different-data"
			}
			buckets[k]++
			if len(samples[k]) < 6 {
				samples[k] = append(samples[k], fmt.Sprintf("%q\n     cand=%v %v\n     ref =%v %v", q, a.Cols, a.Rows, b.Cols, b.Rows))
			}
		}
	}
	t.Logf("%s: ref outcome stats %v, mismatch buckets %d", name, stats, len(buckets))
	for k, c := range buckets {
		t.Logf("BUCKET %s count=%d", k, c)
		for _, s := range samples[k] {
			t.Logf("   %s", s)
		}
	}
}

func trunc(s string) string {
	if len(s) > 40 {
		return s[:40]
	}
	return s
}

func TestDiffValid(t *testing.T)   { diff(t, "valid", 300000, 1, false, false) }
func TestDiffMutated(t *testing.T) { diff(t, "mutated", 300000, 2, false, true) }
func TestDiffChained(t *testing.T) { diff(t, "chained", 50000, 3, true, false) }

// Hand-picked break queries, each printed for both implementations.
func TestHand(t *testing.T) {
	qs := []string{
		`from o | where id < 3 = true | keep id`,
		`from o | where 1 = 1 = true | keep id`,
		`from o | where id = 1 != false | keep id`,
		`from o | derive x = 1 < 2 < 3 | keep x`,
		`from o | where t ~ "a" ~ "b"`,
		`from o | drop id, n, t, b, m, e`,
		`from o | drop id, n, t, b, m, e | derive x = 1`,
		`from none`,
		`from none | where true`,
		`from none | derive x = 1`,
		`from o | keep id | take 99999999999999999999`,
		`from o | take 2.0`,
		`from o | take 1 | take 0 | keep id`,
		`from o | keep id, [id]`,
		`from o | drop id, id | take 1`,
		`from o | group id, id agg c = count() | take 1`,
		`from o | group t agg t = count() | take 2`,
		`from o | derive x = -0, y = 0 | keep x, y | take 1`,
		`from o | group e agg c = count(), s = sum(e), a = avg(e), mi = min(e), ma = max(e)`,
		`from o | group e agg mi = min(b)`,
		`from o | group e agg mi = min(m)`,
		`from o | group e agg c = count(id + t)`,
		`from o | group e agg s = sum(null), c = count(null), mx = max(null)`,
		`from o | sort m | keep m`,
		`from o | sort m desc | keep m`,
		`from o | derive id = id * 2, z = id + 1 | keep id, z | take 2`,
		`from o | derive z = z`,
		`from empty | where nosuch`,
		`from empty | keep nosuch`,
		`from empty | sort nosuch`,
		`from empty | group a agg s = sum(nosuch)`,
		`from empty | group a agg s = sum(a)`,
		`from empty | where 1`,
		`from o | where 1`,
		`from o | where "x"`,
		`from o | where null`,
		`from o | where not 1`,
		`from o | where true or 1`,
		`from o | where 1 ~ "a"`,
		`from o | where null ~ 1`,
		`from o | where -"a"`,
		`from o | where - null`,
		`from o | derive x = 5 % 0, y = 5 / 0, w = -5 % 3 | keep x, y, w | take 1`,
		`from o | derive x = 1 + null, y = "a" + null, z = "a" + 1`,
		`from o | where "a" < 1`,
		`from o | where null < 1 | keep id`,
		`from [from] | keep [order date]`,
		`from from`,
		`from o | keep from`,
		`from o | from o`,
		`from o where true`,
		`from o |`,
		`| from o`,
		``,
		"   \n\t ",
		`where true`,
		`from o | foo`,
		`from nosuch | foo`,
		`from nosuch | keep`,
		`from o | where "\n"`,
		`from o | where "abc`,
		`from o | where "abc\`,
		`from o | keep [id`,
		`from o | keep []`,
		`from o | where 1. = 1`,
		`from o | where .5 = 1`,
		`from o | where a.b`,
		`from o | take -1`,
		`from o | skip`,
		`from o | group id agg x = foo()`,
		`from o | group id agg x = sum()`,
		`from o | group id agg x = sum(id, n)`,
		`from o | group id agg x = count(id, n)`,
		`from o | group id`,
		`from o | group agg x = count()`,
		`from o | sort id asc desc`,
		`from o | sort id, `,
		`from o | where id = 1 and`,
		`from o | where not not true | take 1 | keep id`,
		`from o | where - - 1 = 1 | take 1 | keep id`,
		`from o | where id=1|keep id`,
		`from o | where id<=1 | keep id`,
		`from o | where id ! = 1`,
		`from o | where id & 1`,
		`from o | keep é`,
		`from o | where t = "é" `,
	}
	for _, q := range qs {
		a, b := runC(q), runR(q)
		mark := "same"
		if !reflect.DeepEqual(a, b) {
			mark = "DIFF"
		}
		t.Logf("%s %q\n   cand=%s %v %v %s\n   ref =%s %v %v %s", mark, q, a.Class, a.Cols, a.Rows, a.Pan, b.Class, b.Cols, b.Rows, b.Pan)
	}
}

// Library probes outside the query grammar.
func TestLibraryProbes(t *testing.T) {
	big := strings.Repeat("9", 400)
	cT := map[string]*cand.Table{"x": {Columns: []string{"v"}, Rows: [][]string{{big}, {"-" + big}}}}
	rT := map[string]*ref.Table{"x": {Columns: []string{"v"}, Rows: [][]string{{big}, {"-" + big}}}}
	a, e := cand.Run(`from x | group v agg n = count()`, cT)
	b, e2 := ref.Run(`from x | group v agg n = count()`, rT)
	shorten := func(rows [][]string) string {
		s := fmt.Sprint(rows)
		return strings.ReplaceAll(s, big, "<400 nines>")
	}
	t.Logf("overflow cell\n cand=%s %v\n ref =%s %v", shorten(a.Rows), e, shorten(b.Rows), e2)

	// NUL collision in the group key. Each input is tuned to its own key format.
	cT = map[string]*cand.Table{"x": {Columns: []string{"p", "q"}, Rows: [][]string{{"a\x00\x03b", "c"}, {"a", "b\x00\x03c"}}}}
	rT = map[string]*ref.Table{"x": {Columns: []string{"p", "q"}, Rows: [][]string{{"a\x003:b", "c"}, {"a", "b\x003:c"}}}}
	a, e = cand.Run(`from x | group p, q agg n = count()`, cT)
	b, e2 = ref.Run(`from x | group p, q agg n = count()`, rT)
	t.Logf("NUL group collision\n cand=%q %v\n ref =%q %v", a.Rows, e, b.Rows, e2)

	// Nil table in the map and rows shorter than the header.
	func() {
		defer func() { t.Logf("nil table cand recover=%v", recover()) }()
		_, e := cand.Run(`from x`, map[string]*cand.Table{"x": nil})
		t.Logf("nil table cand err=%v", e)
	}()
	func() {
		defer func() { t.Logf("nil table ref recover=%v", recover()) }()
		_, e := ref.Run(`from x`, map[string]*ref.Table{"x": nil})
		t.Logf("nil table ref err=%v", e)
	}()
	func() {
		defer func() { t.Logf("short row cand recover=%v", recover()) }()
		r, e := cand.Run(`from x | keep b`, map[string]*cand.Table{"x": {Columns: []string{"a", "b"}, Rows: [][]string{{"1"}}}})
		t.Logf("short row cand %v %v", r, e)
	}()
	func() {
		defer func() { t.Logf("short row ref recover=%v", recover()) }()
		r, e := ref.Run(`from x | keep b`, map[string]*ref.Table{"x": {Columns: []string{"a", "b"}, Rows: [][]string{{"1"}}}})
		t.Logf("short row ref %v %v", r, e)
	}()
	// Duplicate header names.
	r1, e1 := cand.Run(`from x | keep a`, map[string]*cand.Table{"x": {Columns: []string{"a", "a"}, Rows: [][]string{{"1", "2"}}}})
	r2, e22 := ref.Run(`from x | keep a`, map[string]*ref.Table{"x": {Columns: []string{"a", "a"}, Rows: [][]string{{"1", "2"}}}})
	t.Logf("dup header cand=%v %v ref=%v %v", r1, e1, r2, e22)
	// Input tables must not change.
	tb := tablesC()
	cand.Run(`from o | derive n = 1, z = 2 | sort id desc | keep n`, tb)
	if !reflect.DeepEqual(tb["o"].Rows, rowsSrc) {
		t.Errorf("input mutated")
	}
	// Error messages.
	for _, q := range []string{`from o | where 1`, `from o | keep "x"`, `from o | keep nosuch`, `from nosuch`} {
		_, e := cand.Run(q, tablesC())
		t.Logf("%s => %v", q, e)
	}
}

func TestPerf(t *testing.T) {
	n := 300000
	cc := &cand.Table{Columns: []string{"a", "b", "c"}, Rows: make([][]string, n)}
	rc := &ref.Table{Columns: []string{"a", "b", "c"}, Rows: cc.Rows}
	for i := range cc.Rows {
		cc.Rows[i] = []string{fmt.Sprint(i % 1000), fmt.Sprint(i), "x"}
	}
	q := `from x | where a > 10 and b % 2 = 0 | derive d = a + b | group a agg s = sum(d), n = count() | sort s desc`
	s := time.Now()
	cand.Run(q, map[string]*cand.Table{"x": cc})
	dc := time.Since(s)
	s = time.Now()
	ref.Run(q, map[string]*ref.Table{"x": rc})
	t.Logf("cand=%v ref=%v", dc, time.Since(s))
}
