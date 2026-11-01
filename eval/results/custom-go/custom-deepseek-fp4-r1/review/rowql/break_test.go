// Break tests for rowql. Package rowql_test, copied beside rowql.go in a
// throwaway container. Run by run_break.sh against the model code and the
// reference, so a test that fails on both points at the test or at the spec.
package rowql_test

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"rowql"
)

func tbls() map[string]*rowql.Table {
	return map[string]*rowql.Table{
		"t": {Columns: []string{"id", "note", "flag", "n"}, Rows: [][]string{
			{"1", "", "true", "5"},
			{"2", "x", "false", ""},
			{"3", "", "", "-1.50"},
		}},
		"c": {Columns: []string{"k", "b"}, Rows: [][]string{{"solo", "true"}}},
		"bn": {Columns: []string{"k", "b"}, Rows: [][]string{
			{"g", "true"}, {"g", ""},
		}},
		"e":    {Columns: []string{"a", "b"}, Rows: [][]string{}},
		"none": {},
		"from": {Columns: []string{"where", "a b"}, Rows: [][]string{{"1", "2"}}},
	}
}

func rows(res *rowql.Table) string {
	var out []string
	for _, r := range res.Rows {
		out = append(out, strings.Join(r, ","))
	}
	return strings.Join(out, ";")
}

// ok asserts a query succeeds with the given columns and rows (";" and ",").
func ok(t *testing.T, q, cols, want string) {
	t.Helper()
	res, err := rowql.Run(q, tbls())
	if err != nil {
		t.Errorf("%s: unexpected error %v", q, err)
		return
	}
	if res.Columns == nil || res.Rows == nil {
		t.Errorf("%s: nil Columns or Rows", q)
		return
	}
	if got := strings.Join(res.Columns, ","); got != cols {
		t.Errorf("%s: columns %q, want %q", q, got, cols)
	}
	if got := rows(res); got != want {
		t.Errorf("%s: rows %q, want %q", q, got, want)
	}
}

// bad asserts a query fails with exactly the sentinel and a nil table.
func bad(t *testing.T, q string, want error) {
	t.Helper()
	res, err := rowql.Run(q, tbls())
	if err == nil {
		t.Errorf("%s: want %v, got rows %q", q, want, rows(res))
		return
	}
	if res != nil {
		t.Errorf("%s: non-nil table with error", q)
	}
	all := []error{rowql.ErrSyntax, rowql.ErrType, rowql.ErrUnknownColumn, rowql.ErrUnknownTable}
	for _, s := range all {
		if errors.Is(err, s) != (s == want) {
			t.Errorf("%s: err %v, want only %v", q, err, want)
		}
	}
}

// --- Suspected defects ---

// Spec: "and, or, not: ... null counts as false". So not null is true.
func TestNotNullIsTrue(t *testing.T) {
	ok(t, `from t | where not null | keep id`, "id", "1;2;3")
	ok(t, `from t | where not note = "x" | keep id`, "id", "1;3") // comparison, not null operand
	ok(t, `from t | where id = 3 | derive x = not flag | keep x`, "x", "true")
	ok(t, `from t | where not flag | keep id`, "id", "2;3")
	ok(t, `from t | where id = 1 | derive x = not not null | keep x`, "x", "false")
}

// Spec: min/max: "that type must be number or text (ErrType otherwise)".
func TestMinMaxSingleBool(t *testing.T) {
	bad(t, `from c | group k agg m = max(b)`, rowql.ErrType)
	bad(t, `from c | group k agg m = min(b)`, rowql.ErrType)
	bad(t, `from bn | group k agg m = max(b)`, rowql.ErrType)
	bad(t, `from c | group k agg m = min(true)`, rowql.ErrType)
}

// Spec: only a keep list is listed as a duplicate-name syntax error.
func TestDropDuplicateAllowed(t *testing.T) {
	ok(t, `from c | drop b, b`, "k", "solo")
}

// Spec: two values are equal if same type and same formatted text. A NUL in a
// cell must not merge different keys.
func TestGroupKeyNulCollision(t *testing.T) {
	tb := map[string]*rowql.Table{"x": {Columns: []string{"a", "b"}, Rows: [][]string{
		{"p\x003:q", "r"},
		{"p", "q\x003:r"},
	}}}
	res, err := rowql.Run(`from x | group a, b agg n = count()`, tb)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Rows) != 2 {
		t.Errorf("want 2 groups, got %d: %q", len(res.Rows), res.Rows)
	}
}

// Spec: take "all rows if n is larger"; INT is any digit string. Reference
// also rejects this, so treat a failure as a spec ambiguity.
func TestTakeHugeInt(t *testing.T) {
	ok(t, `from c | take 99999999999999999999 | keep k`, "k", "solo")
	ok(t, `from c | skip 99999999999999999999 | keep k`, "k", "")
}

// Spec is silent on a nil table entry. It must not panic.
func TestNilTableEntry(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("panic: %v", r)
		}
	}()
	_, err := rowql.Run(`from x`, map[string]*rowql.Table{"x": nil})
	t.Logf("err = %v", err)
}

// --- Spec sweep: expected to pass on a correct implementation ---

func TestCellConversion(t *testing.T) {
	cells := map[string]string{
		"007": "7", "1.50": "1.5", "-3.0": "-3", "-0": "-0", "0.10": "0.1",
		"+1": "+1", "1e5": "1e5", "0x10": "0x10", " 1": " 1", "1 ": "1 ", ".5": ".5", "1.": "1.",
		"-": "-", "--1": "--1", "TRUE": "TRUE", "True": "True", "1_000": "1_000",
		"Inf": "Inf", "NaN": "NaN", "1\n": "1\n", "true ": "true ",
		"100000000000000000000000": "100000000000000000000000",
	}
	for in, want := range cells {
		res, err := rowql.Run(`from x`, map[string]*rowql.Table{"x": {Columns: []string{"a"}, Rows: [][]string{{in}}}})
		if err != nil {
			t.Fatal(err)
		}
		if got := res.Rows[0][0]; got != want {
			t.Errorf("cell %q: got %q, want %q", in, got, want)
		}
	}
}

func TestExprPrecedence(t *testing.T) {
	for _, c := range [][2]string{
		{`1 + 2 * 3`, "7"},
		{`(1 + 2) * 3`, "9"},
		{`10 - 3 - 2`, "5"},
		{`20 / 2 / 5`, "2"},
		{`7 % 4 * 2`, "6"},
		{`- 2 * 3`, "-6"},
		{`- - - 2`, "-2"},
		{`-7 % 3`, "-1"},
		{`7 % -3`, "1"},
		{`1 + 1 = 2`, "true"},
		{`not true = false`, "true"},
		{`not false and false`, "false"},
		{`true or false and false`, "true"},
		{`not not true`, "true"},
		{`1 / 0`, ""},
		{`1 % 0`, ""},
		{`null + 1`, ""},
		{`- null`, ""},
		{`null = null`, "false"},
		{`null != 1`, "false"},
		{`null ~ "a"`, "false"},
		{`null and null`, "false"},
		{`null or true`, "true"},
		{`"abc" ~ ""`, "true"},
		{`"" ~ ""`, "true"},
		{`"a" < "b"`, "true"},
		{`"B" < "a"`, "true"},
		{`false < true`, "true"},
		{`true <= true`, "true"},
		{`""`, ""},
		{`"a\"\\b"`, `a"\b`},
		{"\"é\n\"", "é\n"},
		{`0.1 + 0.2`, "0.30000000000000004"},
	} {
		ok(t, `from c | derive v = `+c[0]+` | keep v`, "v", c[1])
	}
	bad(t, `from c | derive v = 1 < 2 < 3`, rowql.ErrType) // (1<2) < 3
	bad(t, `from c | derive v = "a" = 1`, rowql.ErrType)
	bad(t, `from c | derive v = null and 1`, rowql.ErrType)
	bad(t, `from c | derive v = not "a"`, rowql.ErrType)
	bad(t, `from c | derive v = -true`, rowql.ErrType)
	bad(t, `from c | derive v = 1 ~ "a"`, rowql.ErrType)
	bad(t, `from c | derive v = 1 / "a"`, rowql.ErrType)
	bad(t, `from c | where "x"`, rowql.ErrType)
	bad(t, `from c | where 1`, rowql.ErrType)
	bad(t, `from c | derive v = 1 = not true`, rowql.ErrSyntax)
	bad(t, `from c | derive v = - not true`, rowql.ErrSyntax)
}

func TestLexicalAndGrammar(t *testing.T) {
	for _, q := range []string{
		`from c | keep k, [k]`, `from c | keep é`, `from c | take 1.0`, `from c | take +1`,
		`from c | take 1x`, `from c | where 1.2.3 = 1`, `from c | where 1 <> 2`, `from c | where 1 =< 2`,
		"from c | where \"a\\", `from [`, `from []`, `from c ||`, `from c | | take 1`,
		`from c | sort k asc desc`, `from c | sort k,`, `from c | derive x = 1,`,
		`from c | group k agg n = count(*)`, `from c | group k agg n = sum(1, 2)`,
		`from c | group k agg n = count() extra`, `from c | group k agg [count] = [count]()`,
		`from c | where sum(1) = 1`, `from c | keep count`, `from c | derive true = 1`,
		`from from`, `FROM c`, `from c | KEEP k`, `from c | [keep] k`, `"from" c`, `1`,
		`from c, c`, `from c | take`, `from c | take 1, 2`,
	} {
		bad(t, q, rowql.ErrSyntax)
	}
	// Syntax errors win over runtime errors because parsing comes first.
	bad(t, `from missing | take x`, rowql.ErrSyntax)
	// Case sensitive keywords mean these are ordinary names.
	ok(t, `from c | derive WHERE = 1, Count = 2 | keep WHERE, Count`, "WHERE,Count", "1,2")
	ok(t, `from [from] | keep [a b], [where]`, "a b,where", "2,1")
	ok(t, `from [from] | derive [x y] = [a b] + [where] | keep [x y]`, "x y", "3")
	ok(t, "from\tc\r\n|\ntake\n1|keep k", "k", "solo")
	ok(t, `from c|take 007|keep k`, "k", "solo")
}

func TestUnknownNames(t *testing.T) {
	for q, name := range map[string]string{
		`from e | where zz`:                        `"zz"`,
		`from e | where true or (1 = zz)`:          `"zz"`,
		`from e | derive a = -zz`:                  `"zz"`,
		`from e | derive q = 1, r = q + zz`:        `"zz"`,
		`from e | keep a, zz`:                      `"zz"`,
		`from e | drop a, zz`:                      `"zz"`,
		`from e | sort a, zz desc`:                 `"zz"`,
		`from e | group zz agg n = count()`:        `"zz"`,
		`from e | group a agg n = count(zz)`:       `"zz"`,
		`from e | group a agg n = count(), m = n`:  "",
		`from e | keep [we"ird]`:                   `"we\"ird"`,
		`from e | derive self = self`:              `"self"`,
		`from e | group a agg x = count(), y = sum(x)`: `"x"`,
	} {
		_, err := rowql.Run(q, tbls())
		if name == "" {
			if !errors.Is(err, rowql.ErrSyntax) {
				t.Errorf("%s: %v", q, err)
			}
			continue
		}
		if !errors.Is(err, rowql.ErrUnknownColumn) || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: err %v, want unknown column %s", q, err, name)
		}
	}
	_, err := rowql.Run(`from [no such]`, tbls())
	if !errors.Is(err, rowql.ErrUnknownTable) || !strings.Contains(err.Error(), `"no such"`) {
		t.Errorf("unknown table: %v", err)
	}
	if _, err := rowql.Run(`from x`, nil); !errors.Is(err, rowql.ErrUnknownTable) {
		t.Errorf("nil map: %v", err)
	}
}

func TestStages(t *testing.T) {
	ok(t, `from none`, "", "")
	ok(t, `from none | take 1`, "", "")
	ok(t, `from none | skip 1`, "", "")
	ok(t, `from e`, "a,b", "")
	ok(t, `from e | where a = 1`, "a,b", "")
	ok(t, `from e | sort a desc`, "a,b", "")
	ok(t, `from e | derive c = a + "x"`, "a,b,c", "") // no rows, no type error
	ok(t, `from e | group a agg s = sum(b), m = max(b)`, "a,s,m", "")
	ok(t, `from t | where false`, "id,note,flag,n", "")
	ok(t, `from t | skip 3 | keep id`, "id", "")
	ok(t, `from t | take 0 | keep id`, "id", "")
	ok(t, `from t | derive n = 1, n = n + 1, m = n * 2 | keep id, n, m | take 1`, "id,n,m", "1,2,4")
	ok(t, `from t | derive id = id * 10 | take 1`, "id,note,flag,n", "10,,true,5")
	ok(t, `from t | keep n, id | where id = 1`, "n,id", "5,1")
	ok(t, `from t | sort note desc, id desc | keep id`, "id", "2;3;1")
	ok(t, `from t | sort flag | keep id`, "id", "3;2;1")
	ok(t, `from t | sort flag desc | keep id`, "id", "1;2;3")
	ok(t, `from t | sort id, id desc | keep id`, "id", "1;2;3")
	ok(t, `from t | group note agg c = count(), d = count(n), s = sum(n), a = avg(n), lo = min(n), hi = max(n)`,
		"note,c,d,s,a,lo,hi", ",2,2,3.5,1.75,-1.5,5;x,1,0,0,,,")
	ok(t, `from t | group flag, note agg c = count()`, "flag,note,c", "true,,1;false,x,1;,,1")
	ok(t, `from t | group note agg c = count(note)`, "note,c", ",0;x,1")
	ok(t, `from t | group note agg s = sum(id / 0)`, "note,s", ",0;x,0")
	bad(t, `from t | group note agg s = sum(note)`, rowql.ErrType)
	bad(t, `from t | group id agg s = min(id = 1)`, rowql.ErrType)
	bad(t, `from t | group note agg s = count(note + 1)`, rowql.ErrType)
	bad(t, `from t | group id agg s = avg(flag)`, rowql.ErrType)
}

func TestInputNotMutated(t *testing.T) {
	in := tbls()
	snap := fmt.Sprint(in["t"].Columns, in["t"].Rows)
	for _, q := range []string{
		`from t | sort id desc`, `from t | derive id = 0, zz = 1`, `from t | drop id`,
		`from t | group id agg n = count()`, `from t | keep id`,
	} {
		if _, err := rowql.Run(q, in); err != nil {
			t.Fatal(err)
		}
	}
	if got := fmt.Sprint(in["t"].Columns, in["t"].Rows); got != snap {
		t.Errorf("input mutated: %s vs %s", got, snap)
	}
}

// Stage results must not alias each other when a later derive writes in place.
func TestNoAliasingAcrossStages(t *testing.T) {
	res, err := rowql.Run(`from t | take 2 | derive id = 9 | sort id | skip 1 | derive zz = id + 1, id = 0`, tbls())
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(res.Rows[0], []string{"0", "x", "false", "", "10"}) {
		t.Errorf("rows %q", res.Rows)
	}
}

func TestConcurrentRun(t *testing.T) {
	in := tbls()
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				if _, err := rowql.Run(`from t | derive x = id + 1 | sort x desc | group note agg n = sum(x)`, in); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
}

// --- Timing: logs only, read with -v ---

func reversed(n int) map[string]*rowql.Table {
	r := make([][]string, n)
	for i := range r {
		r[i] = []string{fmt.Sprint(n - i)}
	}
	return map[string]*rowql.Table{"x": {Columns: []string{"a"}, Rows: r}}
}

func TestTimingSortReversed(t *testing.T) {
	for _, n := range []int{10000, 20000, 40000, 80000} {
		in := reversed(n)
		start := time.Now()
		if _, err := rowql.Run(`from x | sort a`, in); err != nil {
			t.Fatal(err)
		}
		t.Logf("sort reversed n=%d: %v", n, time.Since(start).Round(time.Millisecond))
	}
}

func TestTimingWideTable(t *testing.T) {
	const cols, n = 2000, 20000
	c := make([]string, cols)
	for i := range c {
		c[i] = fmt.Sprintf("col%d", i)
	}
	r := make([][]string, n)
	for i := range r {
		r[i] = make([]string, cols)
		r[i][cols-1] = "1"
	}
	in := map[string]*rowql.Table{"x": {Columns: c, Rows: r}}
	start := time.Now()
	if _, err := rowql.Run(`from x | where col1999 = 1 and col1999 > 0 | keep col1999`, in); err != nil {
		t.Fatal(err)
	}
	t.Logf("wide table where: %v", time.Since(start).Round(time.Millisecond))
}
