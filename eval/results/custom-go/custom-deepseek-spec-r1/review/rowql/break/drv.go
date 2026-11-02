// Differential and timing driver; compiled in the module under test (cmd/drv).
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"rowql"
)

func tb(h string, rows ...string) *rowql.Table {
	t := &rowql.Table{Columns: strings.Split(h, ","), Rows: [][]string{}}
	for _, r := range rows {
		t.Rows = append(t.Rows, strings.Split(r, ","))
	}
	return t
}

func tables() map[string]*rowql.Table {
	return map[string]*rowql.Table{
		"t":    tb("a,b,s,v", "1,true,x,", "2,false,y,5", "3,,z,7", "-4.5,true,,0", "1,,x,", "007,false,12,-0"),
		"m":    tb("a,b,s,v", "x,1,,true", ",2,true,a", "5,false,3,b", "x,,q,", "0,0,0,0"),
		"e":    tb("a,b,s,v"),
		"dup":  &rowql.Table{Columns: []string{"a", "a", "b", "s", "v"}, Rows: [][]string{{"1", "2", "3", "x", ""}, {"4", "5", "6", "y", "1"}}},
		"none": &rowql.Table{Columns: []string{}, Rows: [][]string{}},
		"huge": tb("a,b,s,v", strings.Repeat("9", 400)+",1,x,", "-"+strings.Repeat("9", 400)+",2,y,1"),
	}
}

func class(err error) string {
	switch {
	case errors.Is(err, rowql.ErrSyntax):
		return "syntax"
	case errors.Is(err, rowql.ErrType):
		return "type"
	case errors.Is(err, rowql.ErrUnknownColumn):
		return "col"
	case errors.Is(err, rowql.ErrUnknownTable):
		return "table"
	}
	return "OTHER"
}

// safeRun reports a panic as a result class.
func safeRun(q string) (line string) {
	defer func() {
		if r := recover(); r != nil {
			line = fmt.Sprintf("PANIC %v", r)
		}
	}()
	res, err := rowql.Run(q, tables())
	if err != nil {
		if res != nil {
			return "ERR+TABLE " + class(err)
		}
		return "ERR " + class(err)
	}
	b, _ := json.Marshal(res)
	return "OK " + string(b)
}

var r *rand.Rand

func pick(s ...string) string { return s[r.Intn(len(s))] }

func col() string { return pick("a", "b", "s", "v", "a", "b", "s", "v", "x", "[a]", "[b]", "nope", "[from]") }

func expr(d int) string {
	if d <= 0 || r.Intn(4) == 0 {
		return pick(col(), col(), col(), "1", "0", "2.5", `"x"`, `""`, `"12"`, "true", "false", "null")
	}
	switch r.Intn(9) {
	case 0:
		return "(" + expr(d-1) + ")"
	case 1:
		return "-" + expr(d-1)
	case 2:
		return "not " + expr(d-1)
	default:
		return expr(d-1) + " " + pick("=", "!=", "<", "<=", ">", ">=", "~", "+", "-", "*", "/", "%", "and", "or") + " " + expr(d-1)
	}
}

func agg() string {
	switch r.Intn(7) {
	case 0:
		return "count()"
	default:
		return pick("count", "sum", "avg", "min", "max") + "(" + expr(2) + ")"
	}
}

func names(n int) string {
	var o []string
	for i := 0; i < 1+r.Intn(n); i++ {
		o = append(o, col())
	}
	return strings.Join(o, ", ")
}

func stage() string {
	switch r.Intn(9) {
	case 0, 1:
		return "where " + expr(3)
	case 2:
		return "keep " + names(3)
	case 3:
		return "drop " + names(2)
	case 4:
		return "derive " + pick("x", "a", "s", "n") + " = " + expr(3) + pick("", ", y = "+expr(2))
	case 5:
		return "sort " + col() + pick("", " asc", " desc") + pick("", ", "+col()+pick("", " desc"))
	case 6:
		return pick("take", "skip") + " " + pick("0", "1", "2", "3", "100")
	default:
		return "group " + names(2) + " agg " + pick("n", "a", "m") + " = " + agg() + pick("", ", k = "+agg())
	}
}

func gen(n int) {
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	for i := 0; i < n; i++ {
		q := []string{"from " + pick("t", "t", "t", "m", "m", "e", "dup", "none", "nosuch")}
		for j := r.Intn(4); j > 0; j-- {
			q = append(q, stage())
		}
		s := strings.Join(q, " | ")
		if r.Intn(25) == 0 { // token-level corruption
			p := r.Intn(len(s))
			s = s[:p] + pick("!", "&", "'", "\\", "[", "]", "(", ")", "|", ",", ".", "\"") + s[p:]
		}
		b, _ := json.Marshal(s)
		fmt.Fprintln(w, string(b))
	}
}

func diffRun(path string) {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	for sc.Scan() {
		var q string
		if err := json.Unmarshal(sc.Bytes(), &q); err != nil {
			panic(err)
		}
		b, _ := json.Marshal(q)
		fmt.Fprintf(w, "%s\t%s\n", b, safeRun(q))
	}
}

func bench() {
	for _, n := range []int{25000, 50000, 100000, 200000} {
		rows := make([][]string, n)
		for i := range rows {
			rows[i] = []string{strconv.Itoa(n - i), strconv.Itoa(i % 7), "name" + strconv.Itoa(i)}
		}
		tt := map[string]*rowql.Table{"big": {Columns: []string{"k", "m", "s"}, Rows: rows}}
		for _, q := range []string{"from big | sort k", "from big | sort k desc", "from big | sort m, k", "from big"} {
			var ts []time.Duration
			for i := 0; i < 5; i++ {
				runtime.GC()
				t0 := time.Now()
				res, err := rowql.Run(q, tt)
				ts = append(ts, time.Since(t0))
				if err != nil || len(res.Rows) != n {
					panic(fmt.Sprint(err))
				}
				if q == "from big | sort k" && res.Rows[0][0] != "1" {
					panic("not sorted")
				}
			}
			sort.Slice(ts, func(i, j int) bool { return ts[i] < ts[j] })
			fmt.Printf("%7d  %-24s median %8.1f ms  min %8.1f ms\n", n, q, float64(ts[2].Microseconds())/1000, float64(ts[0].Microseconds())/1000)
		}
	}
}

func deep() {
	for _, c := range []struct {
		name string
		q    string
	}{
		{"parens 100k", "from t | where " + strings.Repeat("(", 100000) + "true" + strings.Repeat(")", 100000)},
		{"minus 100k", "from t | derive x = " + strings.Repeat("-", 100000) + "1"},
		{"not 100k", "from t | where " + strings.Repeat("not ", 100000) + "true"},
	} {
		fmt.Println(c.name, strings.Split(safeRun(c.q), " ")[0:2])
	}
}

func main() {
	switch os.Args[1] {
	case "gen":
		seed, _ := strconv.ParseInt(os.Args[2], 10, 64)
		n, _ := strconv.Atoi(os.Args[3])
		r = rand.New(rand.NewSource(seed))
		gen(n)
	case "diff":
		diffRun(os.Args[2])
	case "bench":
		bench()
	case "deep":
		deep()
	}
}
