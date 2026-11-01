package rowql

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

type Table struct {
	Columns []string
	Rows    [][]string
}

var (
	ErrSyntax        = errors.New("rowql: syntax error")
	ErrType          = errors.New("rowql: type error")
	ErrUnknownColumn = errors.New("rowql: unknown column")
	ErrUnknownTable  = errors.New("rowql: unknown table")
)

// Value represents a typed value in the query engine.
type Value struct {
	Kind ValueKind
	B    bool
	N    float64
	S    string
}

type ValueKind int

const (
	VKNull ValueKind = iota
	VKBool
	VKNumber
	VKText
)

func NullVal() Value  { return Value{Kind: VKNull} }
func BoolVal(b bool) Value { return Value{Kind: VKBool, B: b} }
func NumVal(f float64) Value { return Value{Kind: VKNumber, N: f} }
func TxtVal(s string) Value { return Value{Kind: VKText, S: s} }

func (v Value) Format() string {
	switch v.Kind {
	case VKNull:
		return ""
	case VKBool:
		if v.B {
			return "true"
		}
		return "false"
	case VKNumber:
		return strconv.FormatFloat(v.N, 'f', -1, 64)
	case VKText:
		return v.S
	}
	return ""
}

// parseCSVCell converts a CSV cell to a typed Value.
func parseCSVCell(s string) Value {
	if s == "" {
		return NullVal()
	}
	if s == "true" {
		return BoolVal(true)
	}
	if s == "false" {
		return BoolVal(false)
	}
	if isNumberStr(s) {
		f, _ := strconv.ParseFloat(s, 64)
		return NumVal(f)
	}
	return TxtVal(s)
}

func isNumberStr(s string) bool {
	if len(s) == 0 {
		return false
	}
	i := 0
	if s[0] == '-' {
		i = 1
	}
	if i >= len(s) {
		return false
	}
	// Must have at least one digit before dot
	j := i
	for j < len(s) && s[j] != '.' {
		if s[j] < '0' || s[j] > '9' {
			return false
		}
		j++
	}
	if j == i {
		return false
	}
	if j < len(s) && s[j] == '.' {
		j++
		if j >= len(s) {
			return false
		}
		for j < len(s) {
			if s[j] < '0' || s[j] > '9' {
				return false
			}
			j++
		}
	}
	return true
}

// Run parses and executes query against the named tables.
func Run(query string, tables map[string]*Table) (*Table, error) {
	tokens, err := lex(query)
	if err != nil {
		return nil, err
	}
	stages, err := parseQuery(tokens)
	if err != nil {
		return nil, err
	}
	return executeStages(stages, tables)
}

// workTable is the internal representation using typed values.
type workTable struct {
	Columns []string
	Rows    [][]Value
}

func findCol(cols []string, name string) int {
	for i, c := range cols {
		if c == name {
			return i
		}
	}
	return -1
}

func hasCol(cols []string, name string) bool {
	return findCol(cols, name) >= 0
}

func colTypeRank(v Value) int {
	switch v.Kind {
	case VKNull:
		return 0
	case VKBool:
		return 1
	case VKNumber:
		return 2
	case VKText:
		return 3
	}
	return 0
}

func compareValues(a, b Value) int {
	ra, rb := colTypeRank(a), colTypeRank(b)
	if ra != rb {
		if ra < rb {
			return -1
		}
		return 1
	}
	switch a.Kind {
	case VKNull:
		return 0
	case VKBool:
		if a.B == b.B {
			return 0
		}
		if !a.B {
			return -1
		}
		return 1
	case VKNumber:
		if a.N < b.N {
			return -1
		}
		if a.N > b.N {
			return 1
		}
		return 0
	case VKText:
		return strings.Compare(a.S, b.S)
	}
	return 0
}

func sameValue(a, b Value) bool {
	return a.Kind == b.Kind && a.Format() == b.Format()
}

func wrapf(sentinel error, format string, args ...interface{}) error {
	return fmt.Errorf("%w: %s", sentinel, fmt.Sprintf(format, args...))
}
