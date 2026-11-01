package rowql

import (
	"errors"
	"fmt"
	"math"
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

type valueKind int

const (
	kindNull valueKind = iota
	kindBool
	kindNumber
	kindText
)

type value struct {
	kind valueKind
	b    bool
	n    float64
	s    string
}

var nullValue = value{kind: kindNull}

func boolValue(b bool) value   { return value{kind: kindBool, b: b} }
func numValue(f float64) value { return value{kind: kindNumber, n: f} }
func textValue(s string) value { return value{kind: kindText, s: s} }

func (v value) format() string {
	switch v.kind {
	case kindNull:
		return ""
	case kindBool:
		return strconv.FormatBool(v.b)
	case kindNumber:
		return strconv.FormatFloat(v.n, 'f', -1, 64)
	default:
		return v.s
	}
}

func matchesNumber(s string) bool {
	if s == "" {
		return false
	}
	i := 0
	if s[0] == '-' {
		i++
	}
	if i >= len(s) {
		return false
	}
	hasDigit := false
	for i < len(s) && s[i] >= '0' && s[i] <= '9' {
		i++
		hasDigit = true
	}
	if !hasDigit {
		return false
	}
	if i == len(s) {
		return true
	}
	if s[i] != '.' {
		return false
	}
	i++
	if i >= len(s) {
		return false
	}
	for i < len(s) && s[i] >= '0' && s[i] <= '9' {
		i++
	}
	return i == len(s)
}

func parseCell(s string) value {
	if s == "" {
		return nullValue
	}
	if s == "true" {
		return boolValue(true)
	}
	if s == "false" {
		return boolValue(false)
	}
	if matchesNumber(s) {
		if f, err := strconv.ParseFloat(s, 64); err == nil {
			return numValue(f)
		}
	}
	return textValue(s)
}

type tokKind int

const (
	tokEOF tokKind = iota
	tokIdent
	tokNumber
	tokString
	tokPipe
	tokComma
	tokLParen
	tokRParen
	tokEq
	tokNeq
	tokLt
	tokLe
	tokGt
	tokGe
	tokPlus
	tokMinus
	tokStar
	tokSlash
	tokPercent
	tokTilde
	tokBracket
)

type token struct {
	kind tokKind
	text string
}

func lex(input string) ([]token, error) {
	var toks []token
	i := 0
	for i < len(input) {
		c := input[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		switch {
		case c == '|':
			toks = append(toks, token{tokPipe, "|"})
			i++
		case c == ',':
			toks = append(toks, token{tokComma, ","})
			i++
		case c == '(':
			toks = append(toks, token{tokLParen, "("})
			i++
		case c == ')':
			toks = append(toks, token{tokRParen, ")"})
			i++
		case c == '=':
			toks = append(toks, token{tokEq, "="})
			i++
		case c == '!':
			if i+1 < len(input) && input[i+1] == '=' {
				toks = append(toks, token{tokNeq, "!="})
				i += 2
			} else {
				return nil, ErrSyntax
			}
		case c == '<':
			if i+1 < len(input) && input[i+1] == '=' {
				toks = append(toks, token{tokLe, "<="})
				i += 2
			} else {
				toks = append(toks, token{tokLt, "<"})
				i++
			}
		case c == '>':
			if i+1 < len(input) && input[i+1] == '=' {
				toks = append(toks, token{tokGe, ">="})
				i += 2
			} else {
				toks = append(toks, token{tokGt, ">"})
				i++
			}
		case c == '+':
			toks = append(toks, token{tokPlus, "+"})
			i++
		case c == '-':
			toks = append(toks, token{tokMinus, "-"})
			i++
		case c == '*':
			toks = append(toks, token{tokStar, "*"})
			i++
		case c == '/':
			toks = append(toks, token{tokSlash, "/"})
			i++
		case c == '%':
			toks = append(toks, token{tokPercent, "%"})
			i++
		case c == '~':
			toks = append(toks, token{tokTilde, "~"})
			i++
		case c == '[':
			j := i + 1
			for j < len(input) && input[j] != ']' {
				j++
			}
			if j >= len(input) || j == i+1 {
				return nil, ErrSyntax
			}
			toks = append(toks, token{tokBracket, input[i+1 : j]})
			i = j + 1
		case c == '"':
			i++
			var sb strings.Builder
			closed := false
			for i < len(input) {
				ch := input[i]
				if ch == '"' {
					closed = true
					i++
					break
				}
				if ch == '\\' {
					i++
					if i >= len(input) {
						return nil, ErrSyntax
					}
					switch input[i] {
					case '"':
						sb.WriteByte('"')
					case '\\':
						sb.WriteByte('\\')
					default:
						return nil, ErrSyntax
					}
					i++
					continue
				}
				sb.WriteByte(ch)
				i++
			}
			if !closed {
				return nil, ErrSyntax
			}
			toks = append(toks, token{tokString, sb.String()})
		case c >= '0' && c <= '9':
			j := i
			for j < len(input) && input[j] >= '0' && input[j] <= '9' {
				j++
			}
			if j < len(input) && input[j] == '.' {
				j++
				if j >= len(input) || input[j] < '0' || input[j] > '9' {
					return nil, ErrSyntax
				}
				for j < len(input) && input[j] >= '0' && input[j] <= '9' {
					j++
				}
			}
			toks = append(toks, token{tokNumber, input[i:j]})
			i = j
		case (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_':
			j := i + 1
			for j < len(input) {
				ch := input[j]
				if (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' {
					j++
				} else {
					break
				}
			}
			toks = append(toks, token{tokIdent, input[i:j]})
			i = j
		default:
			return nil, ErrSyntax
		}
	}
	toks = append(toks, token{tokEOF, ""})
	return toks, nil
}

func isKeyword(s string) bool {
	switch s {
	case "from", "where", "keep", "drop", "derive", "sort", "asc", "desc", "take", "skip", "group", "agg", "count", "sum", "avg", "min", "max", "and", "or", "not", "true", "false", "null":
		return true
	}
	return false
}

type expr interface {
	eval(row []value, cols []string) (value, error)
}

type literalExpr struct{ v value }
type columnExpr struct{ name string }
type unaryExpr struct {
	op string
	x  expr
}
type binaryExpr struct {
	op    string
	left  expr
	right expr
}

type stage interface{}

type fromStage struct{ name string }
type whereStage struct{ pred expr }
type keepStage struct{ names []string }
type dropStage struct{ names []string }
type deriveItem struct {
	name string
	expr expr
}
type deriveStage struct{ items []deriveItem }
type sortKey struct {
	name string
	desc bool
}
type sortStage struct{ keys []sortKey }
type takeStage struct{ n int }
type skipStage struct{ n int }
type groupAgg struct {
	name string
	fn   string
	arg  expr
}
type groupStage struct {
	groups []string
	aggs   []groupAgg
}

func (e *literalExpr) eval(row []value, cols []string) (value, error) { return e.v, nil }

func (e *columnExpr) eval(row []value, cols []string) (value, error) {
	idx := colIndex(cols, e.name)
	if idx < 0 {
		return value{}, fmt.Errorf("%w: unknown column %q", ErrUnknownColumn, e.name)
	}
	return row[idx], nil
}

func (e *unaryExpr) eval(row []value, cols []string) (value, error) {
	v, err := e.x.eval(row, cols)
	if err != nil {
		return value{}, err
	}
	switch e.op {
	case "not":
		if v.kind == kindNull {
			return boolValue(false), nil
		}
		if v.kind != kindBool {
			return value{}, ErrType
		}
		return boolValue(!v.b), nil
	case "-":
		if v.kind == kindNull {
			return nullValue, nil
		}
		if v.kind != kindNumber {
			return value{}, ErrType
		}
		return numValue(-v.n), nil
	}
	return value{}, ErrSyntax
}

func (e *binaryExpr) eval(row []value, cols []string) (value, error) {
	l, err := e.left.eval(row, cols)
	if err != nil {
		return value{}, err
	}
	r, err := e.right.eval(row, cols)
	if err != nil {
		return value{}, err
	}
	switch e.op {
	case "and", "or":
		if l.kind == kindNull {
			l = boolValue(false)
		}
		if r.kind == kindNull {
			r = boolValue(false)
		}
		if l.kind != kindBool || r.kind != kindBool {
			return value{}, ErrType
		}
		if e.op == "and" {
			return boolValue(l.b && r.b), nil
		}
		return boolValue(l.b || r.b), nil
	case "+", "-", "*", "/", "%":
		if l.kind == kindNull || r.kind == kindNull {
			return nullValue, nil
		}
		if l.kind != kindNumber || r.kind != kindNumber {
			return value{}, ErrType
		}
		switch e.op {
		case "+":
			return numValue(l.n + r.n), nil
		case "-":
			return numValue(l.n - r.n), nil
		case "*":
			return numValue(l.n * r.n), nil
		case "/":
			if r.n == 0 {
				return nullValue, nil
			}
			return numValue(l.n / r.n), nil
		default:
			if r.n == 0 {
				return nullValue, nil
			}
			return numValue(math.Mod(l.n, r.n)), nil
		}
	case "~":
		if l.kind == kindNull || r.kind == kindNull {
			return boolValue(false), nil
		}
		if l.kind != kindText || r.kind != kindText {
			return value{}, ErrType
		}
		return boolValue(strings.Contains(l.s, r.s)), nil
	default:
		if l.kind == kindNull || r.kind == kindNull {
			return boolValue(false), nil
		}
		if l.kind != r.kind {
			return value{}, ErrType
		}
		cmp, err := compareValues(l, r)
		if err != nil {
			return value{}, err
		}
		switch e.op {
		case "=":
			return boolValue(cmp == 0), nil
		case "!=":
			return boolValue(cmp != 0), nil
		case "<":
			return boolValue(cmp < 0), nil
		case "<=":
			return boolValue(cmp <= 0), nil
		case ">":
			return boolValue(cmp > 0), nil
		case ">=":
			return boolValue(cmp >= 0), nil
		}
	}
	return value{}, ErrSyntax
}

func compareValues(a, b value) (int, error) {
	if a.kind != b.kind {
		return 0, ErrType
	}
	switch a.kind {
	case kindNull:
		return 0, nil
	case kindBool:
		if a.b == b.b {
			return 0, nil
		}
		if !a.b {
			return -1, nil
		}
		return 1, nil
	case kindNumber:
		if a.n < b.n {
			return -1, nil
		}
		if a.n > b.n {
			return 1, nil
		}
		return 0, nil
	case kindText:
		return strings.Compare(a.s, b.s), nil
	}
	return 0, ErrType
}

func colIndex(cols []string, name string) int {
	for i, c := range cols {
		if c == name {
			return i
		}
	}
	return -1
}

type parser struct {
	toks []token
	pos  int
}

func newParser(s string) (*parser, error) {
	toks, err := lex(s)
	if err != nil {
		return nil, err
	}
	return &parser{toks: toks}, nil
}

func (p *parser) peek() token { return p.toks[p.pos] }
func (p *parser) next() token { t := p.toks[p.pos]; p.pos++; return t }
func (p *parser) accept(k tokKind) bool {
	if p.peek().kind == k {
		p.pos++
		return true
	}
	return false
}
func (p *parser) expect(k tokKind) (token, error) {
	if p.peek().kind != k {
		return token{}, ErrSyntax
	}
	return p.next(), nil
}

func (p *parser) parseQuery() ([]stage, error) {
	if p.peek().kind == tokEOF {
		return nil, ErrSyntax
	}
	var stages []stage
	first := true
	for {
		if p.peek().kind == tokEOF {
			if first {
				return nil, ErrSyntax
			}
			break
		}
		st, err := p.parseStage(first)
		if err != nil {
			return nil, err
		}
		stages = append(stages, st)
		first = false
		if p.peek().kind == tokEOF {
			break
		}
		if _, err := p.expect(tokPipe); err != nil {
			return nil, err
		}
		if p.peek().kind == tokEOF {
			return nil, ErrSyntax
		}
	}
	return stages, nil
}

func (p *parser) parseName() (string, error) {
	t := p.peek()
	if t.kind == tokIdent {
		if isKeyword(t.text) {
			return "", ErrSyntax
		}
		p.next()
		return t.text, nil
	}
	if t.kind == tokBracket {
		p.next()
		return t.text, nil
	}
	return "", ErrSyntax
}

func (p *parser) parseNameList() ([]string, error) {
	var names []string
	n, err := p.parseName()
	if err != nil {
		return nil, err
	}
	names = append(names, n)
	for p.accept(tokComma) {
		n, err = p.parseName()
		if err != nil {
			return nil, err
		}
		names = append(names, n)
	}
	return names, nil
}

func (p *parser) parseExpr() (expr, error) { return p.parseOr() }

func (p *parser) parseOr() (expr, error) {
	e, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for p.peek().kind == tokIdent && p.peek().text == "or" {
		p.next()
		r, err := p.parseAnd()
		if err != nil {
			return nil, err
		}
		e = &binaryExpr{op: "or", left: e, right: r}
	}
	return e, nil
}

func (p *parser) parseAnd() (expr, error) {
	e, err := p.parseNot()
	if err != nil {
		return nil, err
	}
	for p.peek().kind == tokIdent && p.peek().text == "and" {
		p.next()
		r, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		e = &binaryExpr{op: "and", left: e, right: r}
	}
	return e, nil
}

func (p *parser) parseNot() (expr, error) {
	if p.peek().kind == tokIdent && p.peek().text == "not" {
		p.next()
		x, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "not", x: x}, nil
	}
	return p.parseComparison()
}

func (p *parser) parseComparison() (expr, error) {
	e, err := p.parseAdd()
	if err != nil {
		return nil, err
	}
	for {
		k := p.peek().kind
		if k != tokEq && k != tokNeq && k != tokLt && k != tokLe && k != tokGt && k != tokGe && k != tokTilde {
			break
		}
		op := p.next().text
		r, err := p.parseAdd()
		if err != nil {
			return nil, err
		}
		e = &binaryExpr{op: op, left: e, right: r}
	}
	return e, nil
}

func (p *parser) parseAdd() (expr, error) {
	e, err := p.parseMul()
	if err != nil {
		return nil, err
	}
	for p.peek().kind == tokPlus || p.peek().kind == tokMinus {
		op := p.next().text
		r, err := p.parseMul()
		if err != nil {
			return nil, err
		}
		e = &binaryExpr{op: op, left: e, right: r}
	}
	return e, nil
}

func (p *parser) parseMul() (expr, error) {
	e, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	for p.peek().kind == tokStar || p.peek().kind == tokSlash || p.peek().kind == tokPercent {
		op := p.next().text
		r, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		e = &binaryExpr{op: op, left: e, right: r}
	}
	return e, nil
}

func (p *parser) parseUnary() (expr, error) {
	if p.accept(tokMinus) {
		x, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "-", x: x}, nil
	}
	return p.parsePrimary()
}

func (p *parser) parsePrimary() (expr, error) {
	t := p.peek()
	switch t.kind {
	case tokNumber:
		p.next()
		f, err := strconv.ParseFloat(t.text, 64)
		if err != nil {
			return nil, ErrSyntax
		}
		return &literalExpr{v: numValue(f)}, nil
	case tokString:
		p.next()
		return &literalExpr{v: textValue(t.text)}, nil
	case tokIdent:
		switch t.text {
		case "true":
			p.next()
			return &literalExpr{v: boolValue(true)}, nil
		case "false":
			p.next()
			return &literalExpr{v: boolValue(false)}, nil
		case "null":
			p.next()
			return &literalExpr{v: nullValue}, nil
		}
		if isKeyword(t.text) {
			return nil, ErrSyntax
		}
		p.next()
		return &columnExpr{name: t.text}, nil
	case tokBracket:
		p.next()
		return &columnExpr{name: t.text}, nil
	case tokLParen:
		p.next()
		e, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(tokRParen); err != nil {
			return nil, err
		}
		return e, nil
	}
	return nil, ErrSyntax
}

func (p *parser) parseAgg() (groupAgg, error) {
	t := p.peek()
	if t.kind != tokIdent {
		return groupAgg{}, ErrSyntax
	}
	fn := t.text
	switch fn {
	case "count", "sum", "avg", "min", "max":
	default:
		return groupAgg{}, ErrSyntax
	}
	p.next()
	if _, err := p.expect(tokLParen); err != nil {
		return groupAgg{}, ErrSyntax
	}
	var arg expr
	if fn == "count" && p.peek().kind == tokRParen {
		p.next()
		return groupAgg{fn: "count"}, nil
	}
	if p.peek().kind == tokRParen {
		return groupAgg{}, ErrSyntax
	}
	var err error
	arg, err = p.parseExpr()
	if err != nil {
		return groupAgg{}, err
	}
	if _, err := p.expect(tokRParen); err != nil {
		return groupAgg{}, err
	}
	return groupAgg{fn: fn, arg: arg}, nil
}

func (p *parser) parseStage(first bool) (stage, error) {
	t := p.peek()
	if t.kind != tokIdent {
		return nil, ErrSyntax
	}
	kw := t.text
	if first && kw != "from" {
		return nil, ErrSyntax
	}
	if !first && kw == "from" {
		return nil, ErrSyntax
	}
	p.next()
	switch kw {
	case "from":
		n, err := p.parseName()
		if err != nil {
			return nil, err
		}
		return &fromStage{name: n}, nil
	case "where":
		e, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		return &whereStage{pred: e}, nil
	case "keep":
		ns, err := p.parseNameList()
		if err != nil {
			return nil, err
		}
		seen := map[string]bool{}
		for _, n := range ns {
			if seen[n] {
				return nil, ErrSyntax
			}
			seen[n] = true
		}
		return &keepStage{names: ns}, nil
	case "drop":
		ns, err := p.parseNameList()
		if err != nil {
			return nil, err
		}
		seen := map[string]bool{}
		for _, n := range ns {
			if seen[n] {
				return nil, ErrSyntax
			}
			seen[n] = true
		}
		return &dropStage{names: ns}, nil
	case "derive":
		var items []deriveItem
		for {
			n, err := p.parseName()
			if err != nil {
				return nil, err
			}
			if _, err := p.expect(tokEq); err != nil {
				return nil, err
			}
			e, err := p.parseExpr()
			if err != nil {
				return nil, err
			}
			items = append(items, deriveItem{name: n, expr: e})
			if !p.accept(tokComma) {
				break
			}
		}
		return &deriveStage{items: items}, nil
	case "sort":
		var keys []sortKey
		for {
			n, err := p.parseName()
			if err != nil {
				return nil, err
			}
			desc := false
			if p.peek().kind == tokIdent && p.peek().text == "asc" {
				p.next()
			} else if p.peek().kind == tokIdent && p.peek().text == "desc" {
				p.next()
				desc = true
			}
			keys = append(keys, sortKey{name: n, desc: desc})
			if !p.accept(tokComma) {
				break
			}
		}
		return &sortStage{keys: keys}, nil
	case "take", "skip":
		n, err := p.parseIntLiteral()
		if err != nil {
			return nil, err
		}
		if kw == "take" {
			return &takeStage{n: n}, nil
		}
		return &skipStage{n: n}, nil
	case "group":
		groups, err := p.parseNameList()
		if err != nil {
			return nil, err
		}
		if p.peek().kind != tokIdent || p.peek().text != "agg" {
			return nil, ErrSyntax
		}
		p.next()
		var aggs []groupAgg
		for {
			name, err := p.parseName()
			if err != nil {
				return nil, err
			}
			if _, err := p.expect(tokEq); err != nil {
				return nil, err
			}
			a, err := p.parseAgg()
			if err != nil {
				return nil, err
			}
			a.name = name
			aggs = append(aggs, a)
			if !p.accept(tokComma) {
				break
			}
		}
		return &groupStage{groups: groups, aggs: aggs}, nil
	}
	return nil, ErrSyntax
}

func (p *parser) parseIntLiteral() (int, error) {
	t := p.peek()
	if t.kind != tokNumber || strings.Contains(t.text, ".") {
		return 0, ErrSyntax
	}
	p.next()
	v, err := strconv.Atoi(t.text)
	if err != nil {
		return 0, ErrSyntax
	}
	return v, nil
}

type itable struct {
	cols []string
	rows [][]value
}

func convertIn(t *Table) *itable {
	cols := make([]string, len(t.Columns))
	copy(cols, t.Columns)
	out := &itable{cols: cols, rows: make([][]value, len(t.Rows))}
	for i, r := range t.Rows {
		row := make([]value, len(out.cols))
		for j := range out.cols {
			if j < len(r) {
				row[j] = parseCell(r[j])
			} else {
				row[j] = nullValue
			}
		}
		out.rows[i] = row
	}
	return out
}

func convertOut(t *itable) *Table {
	cols := make([]string, len(t.cols))
	copy(cols, t.cols)
	out := &Table{Columns: cols, Rows: make([][]string, len(t.rows))}
	for i, r := range t.rows {
		row := make([]string, len(r))
		for j, v := range r {
			row[j] = v.format()
		}
		out.Rows[i] = row
	}
	return out
}

func execStages(stages []stage, tables map[string]*Table) (*Table, error) {
	var cur *itable
	for _, st := range stages {
		var err error
		cur, err = execStage(cur, st, tables)
		if err != nil {
			return nil, err
		}
	}
	return convertOut(cur), nil
}

func execStage(cur *itable, st stage, tables map[string]*Table) (*itable, error) {
	switch s := st.(type) {
	case *fromStage:
		t, ok := tables[s.name]
		if !ok {
			return nil, fmt.Errorf("%w: unknown table %q", ErrUnknownTable, s.name)
		}
		return convertIn(t), nil
	case *whereStage:
		if err := validateExprColumns(s.pred, cur.cols); err != nil {
			return nil, err
		}
		out := &itable{cols: cur.cols}
		for _, r := range cur.rows {
			v, err := s.pred.eval(r, cur.cols)
			if err != nil {
				return nil, err
			}
			if v.kind == kindNull {
				continue
			}
			if v.kind != kindBool {
				return nil, ErrType
			}
			if v.b {
				out.rows = append(out.rows, r)
			}
		}
		return out, nil
	case *keepStage:
		idxs := make([]int, len(s.names))
		for i, n := range s.names {
			idxs[i] = colIndex(cur.cols, n)
			if idxs[i] < 0 {
				return nil, fmt.Errorf("%w: unknown column %q", ErrUnknownColumn, n)
			}
		}
		out := &itable{cols: make([]string, len(s.names)), rows: make([][]value, len(cur.rows))}
		for i, n := range s.names {
			out.cols[i] = n
		}
		for i, r := range cur.rows {
			nr := make([]value, len(idxs))
			for j, idx := range idxs {
				nr[j] = r[idx]
			}
			out.rows[i] = nr
		}
		return out, nil
	case *dropStage:
		drop := map[string]bool{}
		for _, n := range s.names {
			if colIndex(cur.cols, n) < 0 {
				return nil, fmt.Errorf("%w: unknown column %q", ErrUnknownColumn, n)
			}
			drop[n] = true
		}
		var keepIdx []int
		var cols []string
		for i, c := range cur.cols {
			if !drop[c] {
				keepIdx = append(keepIdx, i)
				cols = append(cols, c)
			}
		}
		out := &itable{cols: cols, rows: make([][]value, len(cur.rows))}
		for i, r := range cur.rows {
			nr := make([]value, len(keepIdx))
			for j, idx := range keepIdx {
				nr[j] = r[idx]
			}
			out.rows[i] = nr
		}
		return out, nil
	case *deriveStage:
		cols := append([]string(nil), cur.cols...)
		rows := make([][]value, len(cur.rows))
		for i := range cur.rows {
			rows[i] = append([]value(nil), cur.rows[i]...)
		}
		for _, item := range s.items {
			if err := validateExprColumns(item.expr, cols); err != nil {
				return nil, err
			}
			idx := colIndex(cols, item.name)
			if idx < 0 {
				idx = len(cols)
				cols = append(cols, item.name)
			}
			for i := range rows {
				if idx == len(rows[i]) {
					rows[i] = append(rows[i], nullValue)
				}
				v, err := item.expr.eval(rows[i], cols)
				if err != nil {
					return nil, err
				}
				rows[i][idx] = v
			}
		}
		return &itable{cols: cols, rows: rows}, nil
	case *takeStage:
		n := s.n
		if n > len(cur.rows) {
			n = len(cur.rows)
		}
		return &itable{cols: cur.cols, rows: cur.rows[:n]}, nil
	case *skipStage:
		n := s.n
		if n > len(cur.rows) {
			n = len(cur.rows)
		}
		return &itable{cols: cur.cols, rows: cur.rows[n:]}, nil
	case *sortStage:
		return execSort(cur, s)
	case *groupStage:
		return execGroup(cur, s)
	}
	return nil, ErrSyntax
}

func sortCompare(a, b value) int {
	if a.kind != b.kind {
		return int(a.kind) - int(b.kind)
	}
	switch a.kind {
	case kindNull:
		return 0
	case kindBool:
		if a.b == b.b {
			return 0
		}
		if !a.b {
			return -1
		}
		return 1
	case kindNumber:
		if a.n < b.n {
			return -1
		}
		if a.n > b.n {
			return 1
		}
		return 0
	case kindText:
		return strings.Compare(a.s, b.s)
	}
	return 0
}

func execSort(cur *itable, s *sortStage) (*itable, error) {
	idxs := make([]int, len(s.keys))
	for i, k := range s.keys {
		idxs[i] = colIndex(cur.cols, k.name)
		if idxs[i] < 0 {
			return nil, fmt.Errorf("%w: unknown column %q", ErrUnknownColumn, k.name)
		}
	}
	rows := append([][]value(nil), cur.rows...)
	compare := func(a, b []value) int {
		for i, k := range s.keys {
			c := sortCompare(a[idxs[i]], b[idxs[i]])
			if c != 0 {
				if k.desc {
					return -c
				}
				return c
			}
		}
		return 0
	}
	for i := 1; i < len(rows); i++ {
		j := i
		for j > 0 && compare(rows[j-1], rows[j]) > 0 {
			rows[j-1], rows[j] = rows[j], rows[j-1]
			j--
		}
	}
	return &itable{cols: cur.cols, rows: rows}, nil
}

type groupEntry struct {
	keys []value
	rows [][]value
}

func keyString(vals []value) string {
	var b strings.Builder
	for _, v := range vals {
		fmt.Fprintf(&b, "%d:%s\x00", v.kind, v.format())
	}
	return b.String()
}

func execGroup(cur *itable, s *groupStage) (*itable, error) {
	gidxs := make([]int, len(s.groups))
	for i, n := range s.groups {
		gidxs[i] = colIndex(cur.cols, n)
		if gidxs[i] < 0 {
			return nil, fmt.Errorf("%w: unknown column %q", ErrUnknownColumn, n)
		}
	}
	for _, a := range s.aggs {
		if a.arg != nil {
			if err := validateExprColumns(a.arg, cur.cols); err != nil {
				return nil, err
			}
		}
	}
	var order []string
	groups := map[string]*groupEntry{}
	for _, r := range cur.rows {
		keys := make([]value, len(gidxs))
		for i, idx := range gidxs {
			keys[i] = r[idx]
		}
		ks := keyString(keys)
		if _, ok := groups[ks]; !ok {
			order = append(order, ks)
			groups[ks] = &groupEntry{keys: keys}
		}
		groups[ks].rows = append(groups[ks].rows, r)
	}
	outCols := append([]string(nil), s.groups...)
	for _, a := range s.aggs {
		outCols = append(outCols, a.name)
	}
	out := &itable{cols: outCols}
	for _, ks := range order {
		g := groups[ks]
		row := append([]value(nil), g.keys...)
		for _, a := range s.aggs {
			v, err := evalAgg(a, g.rows, cur.cols)
			if err != nil {
				return nil, err
			}
			row = append(row, v)
		}
		out.rows = append(out.rows, row)
	}
	return out, nil
}

func evalAgg(a groupAgg, rows [][]value, cols []string) (value, error) {
	if a.fn == "count" && a.arg == nil {
		return numValue(float64(len(rows))), nil
	}
	var vals []value
	for _, r := range rows {
		v, err := a.arg.eval(r, cols)
		if err != nil {
			return value{}, err
		}
		if v.kind != kindNull {
			vals = append(vals, v)
		}
	}
	switch a.fn {
	case "count":
		return numValue(float64(len(vals))), nil
	case "sum":
		s := 0.0
		for _, v := range vals {
			if v.kind != kindNumber {
				return value{}, ErrType
			}
			s += v.n
		}
		return numValue(s), nil
	case "avg":
		if len(vals) == 0 {
			return nullValue, nil
		}
		s := 0.0
		for _, v := range vals {
			if v.kind != kindNumber {
				return value{}, ErrType
			}
			s += v.n
		}
		return numValue(s / float64(len(vals))), nil
	case "min", "max":
		if len(vals) == 0 {
			return nullValue, nil
		}
		best := vals[0]
		for _, v := range vals[1:] {
			if v.kind != best.kind || (v.kind != kindNumber && v.kind != kindText) {
				return value{}, ErrType
			}
			c, err := compareValues(best, v)
			if err != nil {
				return value{}, err
			}
			if (a.fn == "min" && c > 0) || (a.fn == "max" && c < 0) {
				best = v
			}
		}
		return best, nil
	}
	return value{}, ErrSyntax
}

func Run(query string, tables map[string]*Table) (*Table, error) {
	p, err := newParser(query)
	if err != nil {
		return nil, err
	}
	stages, err := p.parseQuery()
	if err != nil {
		return nil, err
	}
	if p.peek().kind != tokEOF {
		return nil, ErrSyntax
	}
	return execStages(stages, tables)
}

func validateExprColumns(e expr, cols []string) error {
	switch x := e.(type) {
	case *literalExpr:
		return nil
	case *columnExpr:
		if colIndex(cols, x.name) < 0 {
			return fmt.Errorf("%w: unknown column %q", ErrUnknownColumn, x.name)
		}
		return nil
	case *unaryExpr:
		return validateExprColumns(x.x, cols)
	case *binaryExpr:
		if err := validateExprColumns(x.left, cols); err != nil {
			return err
		}
		return validateExprColumns(x.right, cols)
	}
	return nil
}
