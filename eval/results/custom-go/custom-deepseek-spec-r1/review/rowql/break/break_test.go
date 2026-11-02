package rowql_test

// Spec-derived break tests. Run against both the agent code and the reference;
// the reference passing confirms the expectation matches the spec author's reading.

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"rowql"
)

func tbl(h string, rows ...string) *rowql.Table {
	t := &rowql.Table{Columns: strings.Split(h, ","), Rows: [][]string{}}
	for _, r := range rows {
		t.Rows = append(t.Rows, strings.Split(r, ","))
	}
	return t
}

func tables() map[string]*rowql.Table {
	return map[string]*rowql.Table{
		"t":     tbl("a,b,s,v", "1,true,x,", "2,false,y,5", "3,,z,7"),
		"n":     tbl("k,v", "p,", "q,true", "r,false"),
		"g":     tbl("g,v", "u,true", "w,1", "w,2", "x,", "y,a", "y,", "z,1", "z,a", "w,3"),
		"one":   tbl("g,v", "u,1"),
		"empty": tbl("a,b"),
		"fmt":   tbl("x", "007", "1.50", "-3.0", "-0", "1.5", "abc", "true", ""),
		"mix":   tbl("id,x", "1,b", "2,5", "3,", "4,true", "5,a", "6,-1", "7,false", "8,"),
		"stab":  tbl("k,i", "1,a", "2,b", "1,c", "2,d", "1,e"),
	}
}

// want: "ERR:<sentinel>" or rows joined by ';' with cells joined by ','.
type c struct{ q, want string }

func sentinelName(err error) string {
	var n []string
	for name, s := range map[string]error{"syntax": rowql.ErrSyntax, "type": rowql.ErrType, "col": rowql.ErrUnknownColumn, "table": rowql.ErrUnknownTable} {
		if errors.Is(err, s) {
			n = append(n, name)
		}
	}
	if len(n) != 1 {
		return fmt.Sprintf("BAD(%v)", n)
	}
	return n[0]
}

func runCase(t *testing.T, x c) {
	t.Helper()
	res, err := rowql.Run(x.q, tables())
	var got string
	if err != nil {
		if res != nil {
			t.Errorf("%s: non-nil table on error", x.q)
		}
		got = "ERR:" + sentinelName(err)
	} else {
		if res.Columns == nil || res.Rows == nil {
			t.Errorf("%s: nil slices in result", x.q)
		}
		var rs []string
		for _, r := range res.Rows {
			rs = append(rs, strings.Join(r, ","))
		}
		got = strings.Join(rs, ";")
	}
	if got != x.want {
		t.Errorf("query %q\n  got  %q (err=%v)\n  want %q", x.q, got, err, x.want)
	}
}

func group(t *testing.T, name string, cs []c) {
	t.Run(name, func(t *testing.T) {
		for _, x := range cs {
			runCase(t, x)
		}
	})
}

func TestNull(t *testing.T) {
	group(t, "null", []c{
		{`from one | keep g | derive x = not null | keep x`, "true"},
		{`from n | where not v | keep k`, "p;r"},
		{`from n | where v | keep k`, "q"},
		{`from one | derive x = null and true | keep x`, "false"},
		{`from one | derive x = null or true | keep x`, "true"},
		{`from one | derive x = null or null | keep x`, "false"},
		{`from one | derive x = not (null = 1) | keep x`, "true"},
		{`from one | derive x = null = null | keep x`, "false"},
		{`from one | derive x = null != null | keep x`, "false"},
		{`from one | derive x = null ~ "a" | keep x`, "false"},
		{`from one | derive x = null + 1 | keep x`, ""},
		{`from one | derive x = -null | keep x`, ""},
		{`from one | derive x = null + "a" | keep x`, ""},
		{`from one | where null`, ""},
		{`from one | where not null | keep v`, "1"},
		{`from one | where 1 + null | keep v`, ""},
		{`from one | derive x = not 1`, "ERR:type"},
		{`from one | derive x = null and 1`, "ERR:type"},
		{`from one | derive x = false and 1`, "ERR:type"},
		{`from one | derive x = true or "a"`, "ERR:type"},
		{`from one | derive x = false and (1 = "a")`, "ERR:type"},
		{`from one | derive x = true or (1 = "a")`, "ERR:type"},
	})
}

func TestTypes(t *testing.T) {
	group(t, "type", []c{
		{`from one | where 1`, "ERR:type"},
		{`from one | where "a"`, "ERR:type"},
		{`from one | derive x = 1 = "a"`, "ERR:type"},
		{`from one | derive x = true < 1`, "ERR:type"},
		{`from one | derive x = 1 ~ "a"`, "ERR:type"},
		{`from one | derive x = "a" ~ 1`, "ERR:type"},
		{`from one | derive x = true + 1`, "ERR:type"},
		{`from one | derive x = -"a"`, "ERR:type"},
		{`from one | derive x = -true`, "ERR:type"},
		{`from one | derive x = false < true | keep x`, "true"},
		{`from one | derive x = 1 / 0 | keep x`, ""},
		{`from one | derive x = 1 % 0 | keep x`, ""},
		{`from one | derive x = -7 % 2 | keep x`, "-1"},
		{`from one | derive x = 7 % -2 | keep x`, "1"},
		{`from empty | where 1`, ""},
		{`from empty | group a agg x = sum("a")`, ""},
	})
}

func TestAgg(t *testing.T) {
	group(t, "minmax-single", []c{
		{`from g | where g = "u" | group g agg m = min(v)`, "ERR:type"},
		{`from g | where g = "u" | group g agg m = max(v)`, "ERR:type"},
		{`from g | where g = "z" | group g agg m = min(v)`, "ERR:type"},
		{`from g | where g = "x" | group g agg m = min(v), n = max(v)`, "x,,"},
		{`from g | where g = "y" | group g agg m = min(v), n = max(v)`, "y,a,a"},
		{`from g | where g = "w" | group g agg m = min(v), n = max(v)`, "w,1,3"},
		{`from one | group g agg m = min(true)`, "ERR:type"},
		{`from one | group g agg m = max(false)`, "ERR:type"},
		{`from one | group g agg m = min(null)`, "u,"},
		{`from one | group g agg m = sum(null), n = avg(null), c = count(null), d = count()`, "u,0,,0,1"},
		{`from one | group g agg m = sum(true)`, "ERR:type"},
		{`from one | group g agg m = avg("a")`, "ERR:type"},
		{`from one | group g agg m = count(1 = "a")`, "ERR:type"},
		{`from one | group g agg m = count(true)`, "u,1"},
		{`from one | group g agg m = count(nope)`, "ERR:col"},
		{`from empty | group a agg m = count(nope)`, "ERR:col"},
		{`from empty | group nope agg m = count()`, "ERR:col"},
	})
	group(t, "grouping", []c{
		{`from fmt | group x agg n = count()`, "7,1;1.5,2;-3,1;-0,1;abc,1;true,1;,1"},
		{`from one | derive y = "1.5", z = 1.5 | group y, z agg n = count()`, "1.5,1.5,1"},
		{`from one | derive a = 1, b = "1" | group a, b agg n = count() | keep a, b, n`, "1,1,1"},
		{`from t | derive k = "true" | keep k, b | group b agg n = count()`, "true,1;false,1;,1"},
		{`from mix | derive t = "5" | group x agg n = count() | take 2`, "b,1;5,1"},
	})
}

func TestPrecedence(t *testing.T) {
	d := func(e, w string) c { return c{`from one | derive x = ` + e + ` | keep x`, w} }
	group(t, "prec", []c{
		d(`1 + 2 * 3`, "7"), d(`(1 + 2) * 3`, "9"), d(`10 - 2 - 3`, "5"), d(`2 * 3 % 4`, "2"),
		d(`8 / 2 / 2`, "2"), d(`- 2 * 3`, "-6"), d(`--3`, "3"), d(`- - - 3`, "-3"), d(`2 - -3`, "5"),
		d(`1 + 2 = 3`, "true"), d(`not 1 = 2`, "true"), d(`not true = false`, "true"),
		d(`not true or true`, "true"), d(`true or false and false`, "true"),
		d(`not false and false`, "false"), d(`not not true`, "true"),
		d(`1 < 2 = true`, "true"), d(`"abc" ~ "b" = true`, "true"), d(`1 < 2 < 3`, "ERR:type"),
		{`from one | derive x = 1 = not true`, "ERR:syntax"},
		{`from one | derive x = -not true`, "ERR:syntax"},
		{`from one | derive x = 1 + not true`, "ERR:syntax"},
		{`from one | derive x = (1`, "ERR:syntax"},
		{`from one | derive x = 1)`, "ERR:syntax"},
		{`from one | derive x = `, "ERR:syntax"},
		{`from one | derive x = count`, "ERR:syntax"},
		{`from one | derive count = 1`, "ERR:syntax"},
		{`from one | derive [count] = 1 | keep [count]`, "1"},
	})
}

func TestKeepDrop(t *testing.T) {
	group(t, "keepdrop", []c{
		{`from t | keep a, a`, "ERR:syntax"},
		{`from t | keep a, [a]`, "ERR:syntax"},
		{`from t | keep nope, nope`, "ERR:syntax"},
		{`from t | keep a, nope`, "ERR:col"},
		{`from t | keep s, a | take 1`, "x,1"},
		{`from t | drop a, a | take 1 | keep b`, "true"},
		{`from t | drop a, [a], b, s, v`, ";;"},
		{`from t | drop a, nope`, "ERR:col"},
		{`from t | drop nope, nope`, "ERR:col"},
	})
	group(t, "keep-dup-is-syntax-regardless-of-earlier-stages", []c{
		{`from nosuch | keep a, a`, "ERR:syntax"},
		{`from t | keep nope | keep a, a`, "ERR:syntax"},
		{`from t | where nope | keep a, a`, "ERR:syntax"},
		{`from t | where 1 | keep a, a`, "ERR:syntax"},
		{`from nosuch | keep s | keep a, a | take 1`, "ERR:syntax"},
	})
}

func TestIntArgs(t *testing.T) {
	group(t, "int", []c{
		{`from one | take`, "ERR:syntax"}, {`from one | skip`, "ERR:syntax"},
		{`from one | take -1`, "ERR:syntax"}, {`from one | take 1.0`, "ERR:syntax"},
		{`from one | take 1.`, "ERR:syntax"}, {`from one | take x`, "ERR:syntax"},
		{`from one | take "1"`, "ERR:syntax"}, {`from one | take 1 2`, "ERR:syntax"},
		{`from one | take 0`, ""}, {`from one | skip 0 | keep v`, "1"},
		{`from t | take 99 | keep a`, "1;2;3"}, {`from t | skip 99 | keep a`, ""},
		{`from t | take 007 | keep a`, "1;2;3"},
	})
	group(t, "int-overflow-is-grammatical", []c{
		{`from t | take 99999999999999999999 | keep a`, "1;2;3"},
		{`from t | skip 99999999999999999999 | keep a`, ""},
	})
}

func TestLexParse(t *testing.T) {
	group(t, "syntax", []c{
		{``, "ERR:syntax"}, {`   `, "ERR:syntax"}, {`keep a`, "ERR:syntax"},
		{`from t | from t`, "ERR:syntax"}, {`from t |`, "ERR:syntax"}, {`| from t`, "ERR:syntax"},
		{`from t t`, "ERR:syntax"}, {`from from`, "ERR:syntax"}, {`from []`, "ERR:syntax"},
		{`from [t`, "ERR:syntax"}, {`from t | bogus`, "ERR:syntax"}, {`from t | [keep] a`, "ERR:syntax"},
		{`from t | where a ! 1`, "ERR:syntax"}, {`from t | where a & 1`, "ERR:syntax"},
		{`from t | where s = 'x'`, "ERR:syntax"}, {`from t | where s = "x`, "ERR:syntax"},
		{`from t | where s = "\n"`, "ERR:syntax"}, {`from t | where s = "\`, "ERR:syntax"},
		{`from t | where a == 1`, "ERR:syntax"}, {`from t | where .5 < a`, "ERR:syntax"},
		{`from t | where 1.a < a`, "ERR:syntax"}, {`from t | where 1a < a`, "ERR:syntax"},
		{`from t | sort`, "ERR:syntax"}, {`from t | sort a asc desc`, "ERR:syntax"},
		{`from t | sort a,`, "ERR:syntax"}, {`from t | keep`, "ERR:syntax"}, {`from t | keep a,`, "ERR:syntax"},
		{`from t | group a`, "ERR:syntax"}, {`from t | group a agg`, "ERR:syntax"},
		{`from t | group a agg n`, "ERR:syntax"}, {`from t | group a agg n =`, "ERR:syntax"},
		{`from t | group a agg n = a`, "ERR:syntax"}, {`from t | group a agg n = median(a)`, "ERR:syntax"},
		{`from t | group a agg n = sum()`, "ERR:syntax"}, {`from t | group a agg n = count(a, b)`, "ERR:syntax"},
		{`from t | group a agg n = sum(a, b)`, "ERR:syntax"}, {`from t | group a agg n = sum(count())`, "ERR:syntax"},
		{`from t | derive x = sum(a)`, "ERR:syntax"}, {`from t | derive`, "ERR:syntax"},
		{`from t | derive x 1`, "ERR:syntax"}, {`from t | where`, "ERR:syntax"},
		{`from nosuch | bogus`, "ERR:syntax"}, {`from nosuch | where (`, "ERR:syntax"},
		{"from\tt\r\n|\nkeep a | take 1", "1"},
		{`from one | derive x = "a\"b\\c" | keep x`, `a"b\c`},
		{`from one | derive x = "" | where x = "" | keep v`, "1"},
		{`from one | derive x = "" | where x ~ "" | keep v`, "1"},
		{`from one | derive x = "5" | where x = 5`, "ERR:type"},
		{`from one | derive x = "true" | where x`, "ERR:type"},
	})
}

func TestUnknown(t *testing.T) {
	group(t, "unknown", []c{
		{`from nosuch`, "ERR:table"}, {`from [no such]`, "ERR:table"},
		{`from empty | where nope`, "ERR:col"}, {`from empty | keep nope`, "ERR:col"},
		{`from empty | drop nope`, "ERR:col"}, {`from empty | sort nope`, "ERR:col"},
		{`from empty | derive x = nope`, "ERR:col"}, {`from empty | derive x = x`, "ERR:col"},
		{`from empty | derive x = 1, y = x, z = nope`, "ERR:col"},
		{`from empty | derive x = 1, y = x | keep y`, ""},
		{`from t | where false and nope`, "ERR:col"},
	})
	for _, q := range []string{`from nosuch`, `from t | keep nope`, `from t | where nope`, `from t | sort nope`, `from t | group nope agg n = count()`, `from t | drop nope`} {
		_, err := rowql.Run(q, tables())
		name := "nosuch"
		if strings.Contains(q, "nope") {
			name = "nope"
		}
		if err == nil || !strings.Contains(err.Error(), `"`+name+`"`) {
			t.Errorf("%s: %v lacks quoted name", q, err)
		}
	}
}

func TestSortFormat(t *testing.T) {
	group(t, "sort", []c{
		{`from mix | sort x | keep id`, "3;8;7;4;6;2;5;1"},
		{`from mix | sort x desc | keep id`, "1;5;2;6;4;7;3;8"},
		{`from stab | sort k | keep i`, "a;c;e;b;d"},
		{`from stab | sort k desc | keep i`, "b;d;a;c;e"},
		{`from stab | sort k desc, i desc | keep i`, "d;b;e;c;a"},
		{`from fmt | keep x`, "7;1.5;-3;-0;1.5;abc;true;"},
	})
}

// Result must not depend on run: same query, same error text.
func TestDeterministicError(t *testing.T) {
	seen := map[string]int{}
	for i := 0; i < 500; i++ {
		_, err := rowql.Run(`from t | where zz1 = 1 and zz2 = 2 and zz3 = 3`, tables())
		seen[err.Error()]++
	}
	if len(seen) != 1 {
		t.Errorf("error text varies across identical runs: %v", seen)
	}
}

// Groups differ in cell contents; a separator collision must not merge them.
func TestGroupKeyCollision(t *testing.T) {
	tb := map[string]*rowql.Table{"c": {
		Columns: []string{"a", "b"},
		Rows:    [][]string{{"x\x00s:y", "z"}, {"x", "y\x00s:z"}},
	}}
	res, err := rowql.Run(`from c | group a, b agg n = count()`, tb)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Rows) != 2 {
		t.Errorf("distinct groups merged: %q", res.Rows)
	}
}

func TestNoInputMutation(t *testing.T) {
	a, b := tables(), tables()
	for _, q := range []string{`from t | derive a = 9, w = 1`, `from t | sort a desc`, `from t | drop a`, `from t | group s agg n = count()`, `from t | keep v, a`} {
		if _, err := rowql.Run(q, a); err != nil {
			t.Fatal(err)
		}
	}
	if !reflect.DeepEqual(a, b) {
		t.Error("input tables mutated")
	}
}

func TestNilTablePointer(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("panic on nil *Table entry: %v", r)
		}
	}()
	_, _ = rowql.Run(`from x`, map[string]*rowql.Table{"x": nil})
}

func TestConcurrentRun(t *testing.T) {
	shared := tables()
	done := make(chan bool)
	for i := 0; i < 8; i++ {
		go func() {
			defer func() { done <- true }()
			for j := 0; j < 200; j++ {
				for _, q := range []string{`from t | sort a desc | take 2`, `from t | derive a = a + 1, w = 2 | group s agg n = sum(a)`, `from t | where v > 1 | drop b`} {
					if _, err := rowql.Run(q, shared); err != nil {
						t.Error(err)
					}
				}
			}
		}()
	}
	for i := 0; i < 8; i++ {
		<-done
	}
}

func TestNilMap(t *testing.T) {
	_, err := rowql.Run(`from x`, nil)
	if !errors.Is(err, rowql.ErrUnknownTable) {
		t.Errorf("nil map: %v", err)
	}
}
