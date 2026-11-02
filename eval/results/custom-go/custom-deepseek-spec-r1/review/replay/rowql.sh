ls -la
find . -maxdepth 4 -type f -print | sort
cat go.mod
for f in data/*.csv; do echo '---' $f; cat "$f"; done
find cmd -maxdepth 3 -type f -o -type d -print
cat > /app/rowql.go <<'EOF'
package rowql

import (
	"errors"
	"fmt"
	"math"
	"regexp"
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

// Run parses and executes query against the named tables.
func Run(query string, tables map[string]*Table) (*Table, error) {
	toks, err := lex(query)
	if err != nil {
		return nil, err
	}
	p := &parser{toks: toks}
	q, err := p.parseQuery()
	if err != nil {
		return nil, err
	}
	return execute(q, tables)
}

// ---- values ----

type valueKind int

const (
	kNull valueKind = iota
	kBool
	kNumber
	kText
)

type value struct {
	kind valueKind
	b    bool
	n    float64
	s    string
}

func nullValue() value        { return value{kind: kNull} }
func boolValue(b bool) value  { return value{kind: kBool, b: b} }
func numValue(n float64) value { return value{kind: kNumber, n: n} }
func textValue(s string) value { return value{kind: kText, s: s} }

var numberCellRe = regexp.MustCompile(`^-?[0-9]+(\.[0-9]+)?$`)

func parseCell(s string) value {
	if s == "" {
		return nullValue()
	}
	if numberCellRe.MatchString(s) {
		if n, err := strconv.ParseFloat(s, 64); err == nil {
			return numValue(n)
		}
	}
	if s == "true" {
		return boolValue(true)
	}
	if s == "false" {
		return boolValue(false)
	}
	return textValue(s)
}

func formatValue(v value) string {
	switch v.kind {
	case kNull:
		return ""
	case kBool:
		if v.b {
			return "true"
		}
		return "false"
	case kNumber:
		return strconv.FormatFloat(v.n, 'f', -1, 64)
	case kText:
		return v.s
	default:
		return ""
	}
}

func (v value) equalTextKey() string {
	switch v.kind {
	case kNull:
		return "n:"
	case kBool:
		return "b:" + strconv.FormatBool(v.b)
	case kNumber:
		return "d:" + strconv.FormatFloat(v.n, 'f', -1, 64)
	case kText:
		return "s:" + v.s
	default:
		return "?"
	}
}
EOF
cat >> /app/rowql.go <<'EOF'

// ---- lexer ----

type tokenKind int

const (
	tokEOF tokenKind = iota
	tokIdent
	tokBracketName
	tokNumber
	tokString
	tokPipe
	tokComma
	tokLParen
	tokRParen
	tokEq
	tokNeq
	tokLt
	tokLte
	tokGt
	tokGte
	tokPlus
	tokMinus
	tokStar
	tokSlash
	tokPercent
	tokTilde
)

type token struct {
	kind tokenKind
	lit  string
	pos  int
}

var keywords = map[string]bool{
	"from": true, "where": true, "keep": true, "drop": true,
	"derive": true, "sort": true, "asc": true, "desc": true,
	"take": true, "skip": true, "group": true, "agg": true,
	"count": true, "sum": true, "avg": true, "min": true,
	"max": true, "and": true, "or": true, "not": true,
	"true": true, "false": true, "null": true,
}

func isIdentStart(c byte) bool {
	return c == '_' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
}

func isIdentCont(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

func lex(s string) ([]token, error) {
	var toks []token
	i := 0
	for i < len(s) {
		c := s[i]
		switch {
		case c == ' ' || c == '\t' || c == '\r' || c == '\n':
			i++
		case c == '|':
			toks = append(toks, token{kind: tokPipe, lit: "|", pos: i})
			i++
		case c == ',':
			toks = append(toks, token{kind: tokComma, lit: ",", pos: i})
			i++
		case c == '(':
			toks = append(toks, token{kind: tokLParen, lit: "(", pos: i})
			i++
		case c == ')':
			toks = append(toks, token{kind: tokRParen, lit: ")", pos: i})
			i++
		case c == '+':
			toks = append(toks, token{kind: tokPlus, lit: "+", pos: i})
			i++
		case c == '-':
			toks = append(toks, token{kind: tokMinus, lit: "-", pos: i})
			i++
		case c == '*':
			toks = append(toks, token{kind: tokStar, lit: "*", pos: i})
			i++
		case c == '/':
			toks = append(toks, token{kind: tokSlash, lit: "/", pos: i})
			i++
		case c == '%':
			toks = append(toks, token{kind: tokPercent, lit: "%", pos: i})
			i++
		case c == '~':
			toks = append(toks, token{kind: tokTilde, lit: "~", pos: i})
			i++
		case c == '=':
			toks = append(toks, token{kind: tokEq, lit: "=", pos: i})
			i++
		case c == '!':
			if i+1 < len(s) && s[i+1] == '=' {
				toks = append(toks, token{kind: tokNeq, lit: "!=", pos: i})
				i += 2
			} else {
				return nil, fmt.Errorf("%w: unexpected !", ErrSyntax)
			}
		case c == '<':
			if i+1 < len(s) && s[i+1] == '=' {
				toks = append(toks, token{kind: tokLte, lit: "<=", pos: i})
				i += 2
			} else {
				toks = append(toks, token{kind: tokLt, lit: "<", pos: i})
				i++
			}
		case c == '>':
			if i+1 < len(s) && s[i+1] == '=' {
				toks = append(toks, token{kind: tokGte, lit: ">=", pos: i})
				i += 2
			} else {
				toks = append(toks, token{kind: tokGt, lit: ">", pos: i})
				i++
			}
		case isIdentStart(c):
			start := i
			for i < len(s) && isIdentCont(s[i]) {
				i++
			}
			toks = append(toks, token{kind: tokIdent, lit: s[start:i], pos: start})
		case isDigit(c):
			start := i
			for i < len(s) && isDigit(s[i]) {
				i++
			}
			if i < len(s) && s[i] == '.' {
				i++
				for i < len(s) && isDigit(s[i]) {
					i++
				}
			}
			toks = append(toks, token{kind: tokNumber, lit: s[start:i], pos: start})
		case c == '"':
			start := i
			i++
			var b strings.Builder
			closed := false
			for i < len(s) {
				ch := s[i]
				if ch == '"' {
					closed = true
					i++
					break
				}
				if ch == '\\' {
					i++
					if i >= len(s) {
						return nil, fmt.Errorf("%w: unterminated string", ErrSyntax)
					}
					nx := s[i]
					if nx == '"' || nx == '\\' {
						b.WriteByte(nx)
						i++
					} else {
						return nil, fmt.Errorf("%w: invalid escape", ErrSyntax)
					}
				} else {
					b.WriteByte(ch)
					i++
				}
			}
			if !closed {
				return nil, fmt.Errorf("%w: unterminated string", ErrSyntax)
			}
			toks = append(toks, token{kind: tokString, lit: b.String(), pos: start})
		case c == '[':
			start := i
			i++
			j := i
			for j < len(s) && s[j] != ']' {
				j++
			}
			if j >= len(s) || j == i {
				return nil, fmt.Errorf("%w: invalid bracket name", ErrSyntax)
			}
			toks = append(toks, token{kind: tokBracketName, lit: s[i:j], pos: start})
			i = j + 1
		default:
			return nil, fmt.Errorf("%w: unexpected character %q", ErrSyntax, string(c))
		}
	}
	toks = append(toks, token{kind: tokEOF, pos: len(s)})
	return toks, nil
}
EOF
gofmt -w rowql.go && wc -l rowql.go && go test ./...
cat >> /app/rowql.go <<'EOF'

// ---- expressions ----

type expr interface {
	eval(row []value, colIndex map[string]int) (value, error)
}

type litExpr struct{ v value }

func (e *litExpr) eval(_ []value, _ map[string]int) (value, error) { return e.v, nil }

type colExpr struct{ name string }

func (e *colExpr) eval(row []value, colIndex map[string]int) (value, error) {
	i, ok := colIndex[e.name]
	if !ok {
		return value{}, fmt.Errorf("%w: %q", ErrUnknownColumn, e.name)
	}
	return row[i], nil
}

type unaryExpr struct {
	op string
	e  expr
}

func (e *unaryExpr) eval(row []value, cols map[string]int) (value, error) {
	v, err := e.e.eval(row, cols)
	if err != nil {
		return v, err
	}
	switch e.op {
	case "not":
		if v.kind == kNull {
			return boolValue(true), nil
		}
		if v.kind != kBool {
			return value{}, ErrType
		}
		return boolValue(!v.b), nil
	case "-":
		if v.kind == kNull {
			return nullValue(), nil
		}
		if v.kind != kNumber {
			return value{}, ErrType
		}
		return numValue(-v.n), nil
	}
	return value{}, ErrType
}

type binaryExpr struct {
	op    string
	left  expr
	right expr
}

func (e *binaryExpr) eval(row []value, cols map[string]int) (value, error) {
	l, err := e.left.eval(row, cols)
	if err != nil {
		return l, err
	}
	r, err := e.right.eval(row, cols)
	if err != nil {
		return r, err
	}
	switch e.op {
	case "and":
		lb, lok := boolOrNull(l)
		rb, rok := boolOrNull(r)
		if !lok || !rok {
			return value{}, ErrType
		}
		return boolValue(lb && rb), nil
	case "or":
		lb, lok := boolOrNull(l)
		rb, rok := boolOrNull(r)
		if !lok || !rok {
			return value{}, ErrType
		}
		return boolValue(lb || rb), nil
	case "=", "!=", "<", "<=", ">", ">=":
		return compareValues(e.op, l, r)
	case "~":
		if l.kind == kNull || r.kind == kNull {
			return boolValue(false), nil
		}
		if l.kind != kText || r.kind != kText {
			return value{}, ErrType
		}
		return boolValue(strings.Contains(l.s, r.s)), nil
	case "+", "-", "*", "/", "%":
		if l.kind == kNull || r.kind == kNull {
			return nullValue(), nil
		}
		if l.kind != kNumber || r.kind != kNumber {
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
				return nullValue(), nil
			}
			return numValue(l.n / r.n), nil
		case "%":
			if r.n == 0 {
				return nullValue(), nil
			}
			return numValue(math.Mod(l.n, r.n)), nil
		}
	}
	return value{}, ErrType
}
EOF
which go || ls /usr/local/go/bin/go /usr/lib/go*/bin/go 2>/dev/null || find / -name go -type f 2>/dev/null | head
cat >> /app/rowql.go <<'EOF'

func boolOrNull(v value) (bool, bool) {
	if v.kind == kNull {
		return false, true
	}
	if v.kind == kBool {
		return v.b, true
	}
	return false, false
}

func compareValues(op string, l, r value) (value, error) {
	if l.kind == kNull || r.kind == kNull {
		return boolValue(false), nil
	}
	if l.kind != r.kind {
		return value{}, ErrType
	}
	cmp := 0
	switch l.kind {
	case kNumber:
		if l.n < r.n {
			cmp = -1
		} else if l.n > r.n {
			cmp = 1
		}
	case kText:
		cmp = strings.Compare(l.s, r.s)
	case kBool:
		if !l.b && r.b {
			cmp = -1
		} else if l.b && !r.b {
			cmp = 1
		}
	default:
		return value{}, ErrType
	}
	var b bool
	switch op {
	case "=":
		b = cmp == 0
	case "!=":
		b = cmp != 0
	case "<":
		b = cmp < 0
	case "<=":
		b = cmp <= 0
	case ">":
		b = cmp > 0
	case ">=":
		b = cmp >= 0
	}
	return boolValue(b), nil
}

func compareOrdered(l, r value) int {
	if l.kind != r.kind {
		return int(l.kind) - int(r.kind)
	}
	switch l.kind {
	case kNull:
		return 0
	case kBool:
		if l.b == r.b {
			return 0
		}
		if !l.b {
			return -1
		}
		return 1
	case kNumber:
		if l.n < r.n {
			return -1
		}
		if l.n > r.n {
			return 1
		}
		return 0
	case kText:
		return strings.Compare(l.s, r.s)
	}
	return 0
}

func ensureColumns(table *Table, names ...string) error {
	seen := make(map[string]bool)
	for _, n := range names {
		if seen[n] {
			return fmt.Errorf("%w: duplicate column %q", ErrSyntax, n)
		}
		seen[n] = true
		found := false
		for _, c := range table.Columns {
			if c == n {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("%w: %q", ErrUnknownColumn, n)
		}
	}
	return nil
}
EOF
cat >> /app/rowql.go <<'EOF'

// ---- parser ----

type parser struct {
	toks []token
	pos  int
}

func (p *parser) peek() token { return p.toks[p.pos] }
func (p *parser) next() token {
	t := p.toks[p.pos]
	p.pos++
	return t
}
func (p *parser) accept(k tokenKind) (token, bool) {
	if p.peek().kind == k {
		return p.next(), true
	}
	return token{}, false
}
func (p *parser) expect(k tokenKind) (token, error) {
	if p.peek().kind != k {
		return token{}, fmt.Errorf("%w", ErrSyntax)
	}
	return p.next(), nil
}

func isKeyword(s string) bool {
	return keywords[s]
}

func (p *parser) parseName() (string, error) {
	t := p.peek()
	if t.kind == tokBracketName {
		p.next()
		return t.lit, nil
	}
	if t.kind == tokIdent && !isKeyword(t.lit) {
		p.next()
		return t.lit, nil
	}
	return "", fmt.Errorf("%w", ErrSyntax)
}

func (p *parser) parseQuery() (*query, error) {
	if p.peek().kind == tokEOF {
		return nil, fmt.Errorf("%w: empty query", ErrSyntax)
	}
	st, err := p.parseStage()
	if err != nil {
		return nil, err
	}
	if st.kind != stageFrom {
		return nil, fmt.Errorf("%w: first stage must be from", ErrSyntax)
	}
	q := &query{stages: []stage{st}}
	for p.peek().kind == tokPipe {
		p.next()
		st, err := p.parseStage()
		if err != nil {
			return nil, err
		}
		if st.kind == stageFrom {
			return nil, fmt.Errorf("%w: from not allowed here", ErrSyntax)
		}
		q.stages = append(q.stages, st)
	}
	if p.peek().kind != tokEOF {
		return nil, fmt.Errorf("%w: trailing tokens", ErrSyntax)
	}
	return q, nil
}

type stageKind int

const (
	stageFrom stageKind = iota
	stageWhere
	stageKeep
	stageDrop
	stageDerive
	stageSort
	stageTake
	stageSkip
	stageGroup
)

type stage interface {
	kind() stageKind
}

type fromStage struct{ table string }
func (s *fromStage) kind() stageKind { return stageFrom }

type whereStage struct{ e expr }
func (s *whereStage) kind() stageKind { return stageWhere }

type keepStage struct{ cols []string }
func (s *keepStage) kind() stageKind { return stageKeep }

type dropStage struct{ cols []string }
func (s *dropStage) kind() stageKind { return stageDrop }

type deriveItem struct {
	name string
	e    expr
}
type deriveStage struct{ items []deriveItem }
func (s *deriveStage) kind() stageKind { return stageDerive }

type sortKey struct {
	name string
	desc bool
}
type sortStage struct{ keys []sortKey }
func (s *sortStage) kind() stageKind { return stageSort }

type takeStage struct{ n int }
func (s *takeStage) kind() stageKind { return stageTake }

type skipStage struct{ n int }
func (s *skipStage) kind() stageKind { return stageSkip }

type aggKind int

const (
	aggCount aggKind = iota
	aggSum
	aggAvg
	aggMin
	aggMax
)

type aggExpr struct {
	kind aggKind
	e    expr
}

type aggItem struct {
	name string
	agg  aggExpr
}

type groupStage struct {
	groupCols []string
	aggs      []aggItem
}
func (s *groupStage) kind() stageKind { return stageGroup }

type query struct{ stages []stage }
EOF
cat >> /app/rowql.go <<'EOF'

func (p *parser) parseStage() (stage, error) {
	t := p.peek()
	if t.kind != tokIdent {
		return nil, fmt.Errorf("%w: expected stage", ErrSyntax)
	}
	switch t.lit {
	case "from":
		p.next()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		return &fromStage{table: name}, nil
	case "where":
		p.next()
		e, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		return &whereStage{e: e}, nil
	case "keep":
		p.next()
		cols, err := p.parseNameList()
		if err != nil {
			return nil, err
		}
		return &keepStage{cols: cols}, nil
	case "drop":
		p.next()
		cols, err := p.parseNameList()
		if err != nil {
			return nil, err
		}
		return &dropStage{cols: cols}, nil
	case "derive":
		return p.parseDeriveStage()
	case "sort":
		return p.parseSortStage()
	case "take":
		return p.parseIntStage(true)
	case "skip":
		return p.parseIntStage(false)
	case "group":
		return p.parseGroupStage()
	default:
		return nil, fmt.Errorf("%w: unknown stage %q", ErrSyntax, t.lit)
	}
}

func (p *parser) parseNameList() ([]string, error) {
	first, err := p.parseName()
	if err != nil {
		return nil, err
	}
	cols := []string{first}
	for p.peek().kind == tokComma {
		p.next()
		n, err := p.parseName()
		if err != nil {
			return nil, err
		}
		cols = append(cols, n)
	}
	return cols, nil
}

func (p *parser) parseDeriveStage() (stage, error) {
	p.next() // derive
	var items []deriveItem
	for {
		name, err := p.parseName()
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
		items = append(items, deriveItem{name: name, e: e})
		if p.peek().kind != tokComma {
			break
		}
		p.next()
	}
	return &deriveStage{items: items}, nil
}

func (p *parser) parseSortStage() (stage, error) {
	p.next() // sort
	var keys []sortKey
	for {
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		k := sortKey{name: name}
		if p.peek().kind == tokIdent && (p.peek().lit == "asc" || p.peek().lit == "desc") {
			k.desc = p.next().lit == "desc"
		}
		keys = append(keys, k)
		if p.peek().kind != tokComma {
			break
		}
		p.next()
	}
	return &sortStage{keys: keys}, nil
}

func (p *parser) parseIntStage(isTake bool) (stage, error) {
	p.next()
	t := p.next()
	if t.kind != tokNumber || strings.Contains(t.lit, ".") {
		return nil, fmt.Errorf("%w: invalid integer", ErrSyntax)
	}
	n, err := strconv.Atoi(t.lit)
	if err != nil {
		return nil, fmt.Errorf("%w: invalid integer", ErrSyntax)
	}
	if isTake {
		return &takeStage{n: n}, nil
	}
	return &skipStage{n: n}, nil
}

func (p *parser) parseGroupStage() (stage, error) {
	p.next() // group
	cols, err := p.parseNameList()
	if err != nil {
		return nil, err
	}
	if t := p.next(); t.kind != tokIdent || t.lit != "agg" {
		return nil, fmt.Errorf("%w: missing agg", ErrSyntax)
	}
	var aggs []aggItem
	for {
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(tokEq); err != nil {
			return nil, err
		}
		agg, err := p.parseAgg()
		if err != nil {
			return nil, err
		}
		aggs = append(aggs, aggItem{name: name, agg: agg})
		if p.peek().kind != tokComma {
			break
		}
		p.next()
	}
	return &groupStage{groupCols: cols, aggs: aggs}, nil
}

func (p *parser) parseAgg() (aggExpr, error) {
	t := p.next()
	if t.kind != tokIdent {
		return aggExpr{}, fmt.Errorf("%w: expected aggregate", ErrSyntax)
	}
	var kind aggKind
	switch t.lit {
	case "count":
		kind = aggCount
	case "sum":
		kind = aggSum
	case "avg":
		kind = aggAvg
	case "min":
		kind = aggMin
	case "max":
		kind = aggMax
	default:
		return aggExpr{}, fmt.Errorf("%w: unknown aggregate %q", ErrSyntax, t.lit)
	}
	if _, err := p.expect(tokLParen); err != nil {
		return aggExpr{}, err
	}
	var e expr
	if p.peek().kind == tokRParen {
		if kind != aggCount {
			return aggExpr{}, fmt.Errorf("%w: aggregate needs argument", ErrSyntax)
		}
		p.next()
	} else {
		var err error
		e, err = p.parseExpr()
		if err != nil {
			return aggExpr{}, err
		}
		if _, err := p.expect(tokRParen); err != nil {
			return aggExpr{}, err
		}
	}
	return aggExpr{kind: kind, e: e}, nil
}
EOF
cat >> /app/rowql.go <<'EOF'

// ---- expression parser ----

func (p *parser) parseExpr() (expr, error) { return p.parseOr() }

func (p *parser) parseOr() (expr, error) {
	e, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for p.peek().kind == tokIdent && p.peek().lit == "or" {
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
	for p.peek().kind == tokIdent && p.peek().lit == "and" {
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
	if p.peek().kind == tokIdent && p.peek().lit == "not" {
		p.next()
		e, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "not", e: e}, nil
	}
	return p.parseComparison()
}

func tokenOp(k tokenKind) string {
	switch k {
	case tokEq:
		return "="
	case tokNeq:
		return "!="
	case tokLt:
		return "<"
	case tokLte:
		return "<="
	case tokGt:
		return ">"
	case tokGte:
		return ">="
	case tokTilde:
		return "~"
	case tokPlus:
		return "+"
	case tokMinus:
		return "-"
	case tokStar:
		return "*"
	case tokSlash:
		return "/"
	case tokPercent:
		return "%"
	}
	return ""
}

func (p *parser) parseComparison() (expr, error) {
	e, err := p.parseAdd()
	if err != nil {
		return nil, err
	}
	for {
		op := tokenOp(p.peek().kind)
		if op == "" || !(op == "=" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=" || op == "~") {
			break
		}
		p.next()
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
	for {
		op := tokenOp(p.peek().kind)
		if op != "+" && op != "-" {
			break
		}
		p.next()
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
	for {
		op := tokenOp(p.peek().kind)
		if op != "*" && op != "/" && op != "%" {
			break
		}
		p.next()
		r, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		e = &binaryExpr{op: op, left: e, right: r}
	}
	return e, nil
}

func (p *parser) parseUnary() (expr, error) {
	if p.peek().kind == tokMinus {
		p.next()
		e, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "-", e: e}, nil
	}
	return p.parsePrimary()
}

func (p *parser) parsePrimary() (expr, error) {
	t := p.next()
	switch t.kind {
	case tokNumber:
		n, err := strconv.ParseFloat(t.lit, 64)
		if err != nil {
			return nil, fmt.Errorf("%w", ErrSyntax)
		}
		return &litExpr{v: numValue(n)}, nil
	case tokString:
		return &litExpr{v: textValue(t.lit)}, nil
	case tokIdent:
		switch t.lit {
		case "true":
			return &litExpr{v: boolValue(true)}, nil
		case "false":
			return &litExpr{v: boolValue(false)}, nil
		case "null":
			return &litExpr{v: nullValue()}, nil
		}
		if isKeyword(t.lit) {
			return nil, fmt.Errorf("%w", ErrSyntax)
		}
		return &colExpr{name: t.lit}, nil
	case tokBracketName:
		return &colExpr{name: t.lit}, nil
	case tokLParen:
		e, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(tokRParen); err != nil {
			return nil, err
		}
		return e, nil
	default:
		return nil, fmt.Errorf("%w", ErrSyntax)
	}
}
EOF
cat >> /app/rowql.go <<'EOF'

// ---- execution ----

type workTable struct {
	columns []string
	rows    [][]value
}

func execute(q *query, tables map[string]*Table) (*Table, error) {
	var cur *workTable
	for _, st := range q.stages {
		var err error
		cur, err = execStage(st, cur, tables)
		if err != nil {
			return nil, err
		}
	}
	out := &Table{Columns: make([]string, len(cur.columns)), Rows: make([][]string, 0, len(cur.rows))}
	copy(out.Columns, cur.columns)
	for _, row := range cur.rows {
		orow := make([]string, len(row))
		for i, v := range row {
			orow[i] = formatValue(v)
		}
		out.Rows = append(out.Rows, orow)
	}
	return out, nil
}

func execStage(st stage, cur *workTable, tables map[string]*Table) (*workTable, error) {
	switch s := st.(type) {
	case *fromStage:
		return loadNamedTable(s.table, tables)
	case *whereStage:
		return execWhere(s, cur)
	case *keepStage:
		return execKeep(s, cur)
	case *dropStage:
		return execDrop(s, cur)
	case *deriveStage:
		return execDerive(s, cur)
	case *sortStage:
		return execSort(s, cur)
	case *takeStage:
		return execTake(s, cur)
	case *skipStage:
		return execSkip(s, cur)
	case *groupStage:
		return execGroup(s, cur)
	}
	return nil, fmt.Errorf("%w", ErrSyntax)
}

func loadNamedTable(name string, tables map[string]*Table) (*workTable, error) {
	t, ok := tables[name]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrUnknownTable, name)
	}
	wt := &workTable{columns: make([]string, len(t.Columns))}
	copy(wt.columns, t.Columns)
	wt.rows = make([][]value, len(t.Rows))
	for i, row := range t.Rows {
		vr := make([]value, len(t.Columns))
		for j := range t.Columns {
			if j < len(row) {
				vr[j] = parseCell(row[j])
			} else {
				vr[j] = nullValue()
			}
		}
		wt.rows[i] = vr
	}
	return wt, nil
}

func colIndexMap(cols []string) map[string]int {
	m := make(map[string]int, len(cols))
	for i, c := range cols {
		m[c] = i
	}
	return m
}

func execWhere(s *whereStage, cur *workTable) (*workTable, error) {
	idx := colIndexMap(cur.columns)
	out := &workTable{columns: make([]string, len(cur.columns))}
	copy(out.columns, cur.columns)
	for _, row := range cur.rows {
		v, err := s.e.eval(row, idx)
		if err != nil {
			return nil, err
		}
		if v.kind == kNull || (v.kind == kBool && !v.b) {
			continue
		}
		if v.kind != kBool {
			return nil, ErrType
		}
		out.rows = append(out.rows, row)
	}
	return out, nil
}

func execKeep(s *keepStage, cur *workTable) (*workTable, error) {
	if err := ensureColumns(&Table{Columns: cur.columns}, s.cols...); err != nil {
		return nil, err
	}
	idx := colIndexMap(cur.columns)
	positions := make([]int, len(s.cols))
	for i, c := range s.cols {
		positions[i] = idx[c]
	}
	out := &workTable{columns: make([]string, len(s.cols))}
	copy(out.columns, s.cols)
	for _, row := range cur.rows {
		nr := make([]value, len(positions))
		for i, p := range positions {
			nr[i] = row[p]
		}
		out.rows = append(out.rows, nr)
	}
	return out, nil
}

func execDrop(s *dropStage, cur *workTable) (*workTable, error) {
	if err := ensureColumns(&Table{Columns: cur.columns}, s.cols...); err != nil {
		return nil, err
	}
	drop := make(map[string]bool)
	for _, c := range s.cols {
		drop[c] = true
	}
	var keepPos []int
	var cols []string
	for i, c := range cur.columns {
		if !drop[c] {
			keepPos = append(keepPos, i)
			cols = append(cols, c)
		}
	}
	out := &workTable{columns: cols}
	for _, row := range cur.rows {
		nr := make([]value, len(keepPos))
		for i, p := range keepPos {
			nr[i] = row[p]
		}
		out.rows = append(out.rows, nr)
	}
	return out, nil
}
EOF
cat >> /app/rowql.go <<'EOF'

func execDerive(s *deriveStage, cur *workTable) (*workTable, error) {
	out := &workTable{columns: make([]string, len(cur.columns)), rows: make([][]value, len(cur.rows))}
	copy(out.columns, cur.columns)
	for i, row := range cur.rows {
		nr := make([]value, len(row))
		copy(nr, row)
		out.rows[i] = nr
	}
	for _, item := range s.items {
		idx := colIndexMap(out.columns)
		pos, exists := idx[item.name]
		if !exists {
			pos = len(out.columns)
			out.columns = append(out.columns, item.name)
		}
		for i := range out.rows {
			v, err := item.e.eval(out.rows[i], idx)
			if err != nil {
				return nil, err
			}
			if exists {
				out.rows[i][pos] = v
			} else {
				out.rows[i] = append(out.rows[i], v)
			}
		}
	}
	return out, nil
}

func execSort(s *sortStage, cur *workTable) (*workTable, error) {
	idx := colIndexMap(cur.columns)
	for _, k := range s.keys {
		if _, ok := idx[k.name]; !ok {
			return nil, fmt.Errorf("%w: %q", ErrUnknownColumn, k.name)
		}
	}
	out := &workTable{columns: cur.columns, rows: make([][]value, len(cur.rows))}
	copy(out.rows, cur.rows)
	sortRows(out.rows, s.keys, idx)
	return out, nil
}

func sortRows(rows [][]value, keys []sortKey, idx map[string]int) {
	less := func(i, j int) bool {
		for _, k := range keys {
			p := idx[k.name]
			c := compareOrdered(rows[i][p], rows[j][p])
			if c == 0 {
				continue
			}
			if k.desc {
				return c > 0
			}
			return c < 0
		}
		return false
	}
	sortStable(rows, less)
}

func sortStable(rows [][]value, less func(i, j int) bool) {
	for i := 1; i < len(rows); i++ {
		for j := i; j > 0 && less(j, j-1); j-- {
			rows[j], rows[j-1] = rows[j-1], rows[j]
		}
	}
}

func execTake(s *takeStage, cur *workTable) (*workTable, error) {
	out := &workTable{columns: cur.columns}
	n := s.n
	if n > len(cur.rows) {
		n = len(cur.rows)
	}
	out.rows = append(out.rows, cur.rows[:n]...)
	return out, nil
}

func execSkip(s *skipStage, cur *workTable) (*workTable, error) {
	out := &workTable{columns: cur.columns}
	n := s.n
	if n > len(cur.rows) {
		n = len(cur.rows)
	}
	out.rows = append(out.rows, cur.rows[n:]...)
	return out, nil
}
EOF
cat >> /app/rowql.go <<'EOF'

func execGroup(s *groupStage, cur *workTable) (*workTable, error) {
	if err := ensureColumns(&Table{Columns: cur.columns}, s.groupCols...); err != nil {
		return nil, err
	}
	out := &workTable{
		columns: append(append([]string{}, s.groupCols...), aggNames(s.aggs)...),
	}
	idx := colIndexMap(cur.columns)
	groupIdx := make([]int, len(s.groupCols))
	for i, c := range s.groupCols {
		groupIdx[i] = idx[c]
	}
	type group struct {
		keys []value
		rows [][]value
	}
	order := make([]string, 0)
	groups := make(map[string]*group)
	for _, row := range cur.rows {
		keys := make([]value, len(groupIdx))
		var sb strings.Builder
		for i, p := range groupIdx {
			keys[i] = row[p]
			sb.WriteString(row[p].equalTextKey())
			sb.WriteByte(0)
		}
		key := sb.String()
		g, ok := groups[key]
		if !ok {
			g = &group{keys: keys}
			groups[key] = g
			order = append(order, key)
		}
		g.rows = append(g.rows, row)
	}
	for _, key := range order {
		g := groups[key]
		outRow := make([]value, 0, len(g.keys)+len(s.aggs))
		outRow = append(outRow, g.keys...)
		for _, item := range s.aggs {
			v, err := evalAgg(item.agg, g.rows, idx)
			if err != nil {
				return nil, err
			}
			outRow = append(outRow, v)
		}
		out.rows = append(out.rows, outRow)
	}
	return out, nil
}

func aggNames(aggs []aggItem) []string {
	names := make([]string, len(aggs))
	for i, a := range aggs {
		names[i] = a.name
	}
	return names
}

func evalAgg(a aggExpr, rows [][]value, idx map[string]int) (value, error) {
	if a.kind == aggCount && a.e == nil {
		return numValue(float64(len(rows))), nil
	}
	if a.e == nil {
		return value{}, ErrType
	}
	var vals []value
	for _, row := range rows {
		v, err := a.e.eval(row, idx)
		if err != nil {
			return value{}, err
		}
		if v.kind != kNull {
			vals = append(vals, v)
		}
	}
	switch a.kind {
	case aggCount:
		return numValue(float64(len(vals))), nil
	case aggSum:
		s := 0.0
		for _, v := range vals {
			if v.kind != kNumber {
				return value{}, ErrType
			}
			s += v.n
		}
		return numValue(s), nil
	case aggAvg:
		if len(vals) == 0 {
			return nullValue(), nil
		}
		s := 0.0
		for _, v := range vals {
			if v.kind != kNumber {
				return value{}, ErrType
			}
			s += v.n
		}
		return numValue(s / float64(len(vals))), nil
	case aggMin, aggMax:
		if len(vals) == 0 {
			return nullValue(), nil
		}
		for _, v := range vals {
			if v.kind != kNumber && v.kind != kText {
				return value{}, ErrType
			}
		}
		best := vals[0]
		for _, v := range vals[1:] {
			if v.kind != best.kind {
				return value{}, ErrType
			}
			c := compareOrdered(v, best)
			if (a.kind == aggMin && c < 0) || (a.kind == aggMax && c > 0) {
				best = v
			}
		}
		return best, nil
	}
	return value{}, ErrType
}
EOF
/usr/local/go/bin/go build ./...
sed -i 's/st\.kind != stageFrom/st.kind() != stageFrom/; s/st\.kind == stageFrom/st.kind() == stageFrom/' rowql.go
/usr/local/go/bin/go build ./...
cat > /app/cmd/rowql/main.go <<'EOF'
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"rowql"
)

func main() {
	dir := flag.String("d", "/app/data", "directory containing CSV files")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: rowql [-d DIR] QUERY")
	}
	flag.Parse()
	args := flag.Args()
	if len(args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: rowql [-d DIR] QUERY")
		os.Exit(2)
	}
	tables, err := loadTables(*dir)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	res, err := rowql.Run(args[0], tables)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	w := csv.NewWriter(os.Stdout)
	if err := w.Write(res.Columns); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for _, r := range res.Rows {
		if err := w.Write(r); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func loadTables(dir string) (map[string]*rowql.Table, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("rowql: %s: %w", dir, err)
	}
	tables := make(map[string]*rowql.Table)
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".csv") {
			continue
		}
		path := filepath.Join(dir, ent.Name())
		info, err := ent.Info()
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			return nil, fmt.Errorf("rowql: %s: %w", path, err)
		}
		r := csv.NewReader(f)
		records, err := r.ReadAll()
		f.Close()
		if err != nil {
			return nil, fmt.Errorf("rowql: %s: %w", path, err)
		}
		t := &rowql.Table{Columns: []string{}, Rows: [][]string{}}
		if len(records) > 0 {
			t.Columns = records[0]
			t.Rows = records[1:]
		}
		tables[strings.TrimSuffix(ent.Name(), ".csv")] = t
	}
	return tables, nil
}
EOF
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql
/tmp/rowql 'from orders | group customer agg n = count(), spent = sum(amount) | sort spent desc'
/tmp/rowql 'from orders | where amount > 100 | derive total = amount * qty | keep customer,total | take 3'
/tmp/rowql 'from customers | sort active desc, name asc'
grep -n "func (p \*parser) parseQuery\|func (p \*parser) parseUnary\|func lex\|if i < len(s) && s\[i\] == '.'\|func ensureColumns\|func execWhere\|func execDerive\|func execKeep" rowql.go
sed -n '232,250p' rowql.go
sed -n '505,530p' rowql.go
sed -n '1148,1245p' rowql.go
sed -n '236,248p' rowql.go
sed -i "s/if i < len(s) && s\[i\] == '.' {/if i+1 < len(s) \&\& s[i] == '.' \&\& isDigit(s[i+1]) {/" rowql.go
sed -n '240,245p' rowql.go
sed -n '505,530p' rowql.go
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
s=p.read_text()
old='''func ensureColumns(table *Table, names ...string) error {
	seen := make(map[string]bool)
	for _, n := range names {
		if seen[n] {
			return fmt.Errorf("%w: duplicate column %q", ErrSyntax, n)
		}
		seen[n] = true
		found := false
		for _, c := range table.Columns {
			if c == n {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("%w: %q", ErrUnknownColumn, n)
		}
	}
	return nil
}
'''
new='''func ensureColumns(table *Table, names ...string) error {
	for _, n := range names {
		found := false
		for _, c := range table.Columns {
			if c == n {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("%w: %q", ErrUnknownColumn, n)
		}
	}
	return nil
}

func ensureUniqueColumns(names ...string) error {
	seen := make(map[string]bool)
	for _, n := range names {
		if seen[n] {
			return fmt.Errorf("%w: duplicate column %q", ErrSyntax, n)
		}
		seen[n] = true
	}
	return nil
}
'''
if old not in s:
    raise SystemExit('old block not found')
p.write_text(s.replace(old,new,1))
PY
sed -n '1168,1188p' rowql.go
sed -n '1148,1168p' rowql.go
sed -n '1216,1252p' rowql.go
sed -n '1148,1167p' rowql.go
sed -n '1168,1190p' rowql.go
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
s=p.read_text()
old='''func execWhere(s *whereStage, cur *workTable) (*workTable, error) {
\tidx := colIndexMap(cur.columns)
'''
new='''func exprColumns(e expr, out map[string]bool) {
\tswitch x := e.(type) {
\tcase *colExpr:
\t\tout[x.name] = true
\tcase *unaryExpr:
\t\texprColumns(x.e, out)
\tcase *binaryExpr:
\t\texprColumns(x.left, out)
\t\texprColumns(x.right, out)
\t}
}

func validateExprColumns(e expr, cols []string) error {
\tnames := make(map[string]bool)
\texprColumns(e, names)
\tfor n := range names {
\t\tfound := false
\t\tfor _, c := range cols {
\t\t\tif c == n {
\t\t\t\tfound = true
\t\t\t\tbreak
\t\t\t}
\t\t}
\t\tif !found {
\t\t\treturn fmt.Errorf("%w: %q", ErrUnknownColumn, n)
\t\t}
\t}
\treturn nil
}

func execWhere(s *whereStage, cur *workTable) (*workTable, error) {
\tif err := validateExprColumns(s.e, cur.columns); err != nil {
\t\treturn nil, err
\t}
\tidx := colIndexMap(cur.columns)
'''
if old not in s:
    raise SystemExit('where prefix not found')
s=s.replace(old,new,1)
old2='''func execKeep(s *keepStage, cur *workTable) (*workTable, error) {
\tif err := ensureColumns(&Table{Columns: cur.columns}, s.cols...); err != nil {
'''
new2='''func execKeep(s *keepStage, cur *workTable) (*workTable, error) {
\tif err := ensureUniqueColumns(s.cols...); err != nil {
\t\treturn nil, err
\t}
\tif err := ensureColumns(&Table{Columns: cur.columns}, s.cols...); err != nil {
'''
if old2 not in s:
    raise SystemExit('keep prefix not found')
s=s.replace(old2,new2,1)
p.write_text(s)
PY
sed -n '1152,1160p' rowql.go | cat -A
sed -n '1170,1175p' rowql.go | cat -A
grep -n 'func execWhere\|func execKeep\|func execDerive' rowql.go
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
lines=p.read_text().splitlines()
helpers='''func exprColumns(e expr, out map[string]bool) {
\tswitch x := e.(type) {
\tcase *colExpr:
\t\tout[x.name] = true
\tcase *unaryExpr:
\t\texprColumns(x.e, out)
\tcase *binaryExpr:
\t\texprColumns(x.left, out)
\t\texprColumns(x.right, out)
\t}
}

func validateExprColumns(e expr, cols []string) error {
\tnames := make(map[string]bool)
\texprColumns(e, names)
\tfor n := range names {
\t\tfound := false
\t\tfor _, c := range cols {
\t\t\tif c == n {
\t\t\t\tfound = true
\t\t\t\tbreak
\t\t\t}
\t\t}
\t\tif !found {
\t\t\treturn fmt.Errorf("%w: %q", ErrUnknownColumn, n)
\t\t}
\t}
\treturn nil
}
'''.splitlines()
lines[1153:1153]=helpers
# now find line indexes by content
for i,l in enumerate(lines):
    if l=='func execWhere(s *whereStage, cur *workTable) (*workTable, error) {':
        lines.insert(i+1, '\tif err := validateExprColumns(s.e, cur.columns); err != nil {')
        lines.insert(i+2, '\t\treturn nil, err')
        lines.insert(i+3, '\t}')
        break
for i,l in enumerate(lines):
    if l=='func execKeep(s *keepStage, cur *workTable) (*workTable, error) {':
        lines.insert(i+1, '\tif err := ensureUniqueColumns(s.cols...); err != nil {')
        lines.insert(i+2, '\t\treturn nil, err')
        lines.insert(i+3, '\t}')
        break
p.write_text('\n'.join(lines)+'\n')
PY
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
lines=p.read_text().splitlines()
inside=False
for i,l in enumerate(lines):
    if l=='func execDerive(s *deriveStage, cur *workTable) (*workTable, error) {':
        inside=True
    if inside and l=='\tfor _, item := range s.items {':
        lines.insert(i+1, '\t\tif err := validateExprColumns(item.e, out.columns); err != nil {')
        lines.insert(i+2, '\t\t\treturn nil, err')
        lines.insert(i+3, '\t\t}')
        break
p.write_text('\n'.join(lines)+'\n')
PY
/usr/local/go/bin/go build ./...
mkdir -p /tmp/rowqltest && printf 'a,b\n' > /tmp/rowqltest/empty.csv
/tmp/rowql -d /tmp/rowqltest 'from empty | where missing = 1'; echo status:$?
/tmp/rowql 'from orders | keep id,id'; echo status:$?
/tmp/rowql 'from orders | drop id,id | take 1'; echo status:$?
/tmp/rowql 'from orders | take 1.5'; echo status:$?
grep -n 'func ensureColumns\|func ensureUniqueColumns\|func execWhere\|func execDrop\|func execKeep\|func execDerive' rowql.go
sed -n '505,545p' rowql.go
sed -n '1190,1225p' rowql.go
sed -n '1183,1206p' rowql.go
sed -n '1230,1258p' rowql.go
sed -n '1178,1190p' rowql.go
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql
/tmp/rowql -d /tmp/rowqltest 'from empty | where missing = 1'; echo status:$?
/tmp/rowql 'from orders | drop id,id | take 1'; echo status:$?
/tmp/rowql -d /tmp/rowqltest 'from empty | derive x = missing + 1'; echo status:$?
/tmp/rowql -d /tmp/rowqltest 'from empty | derive x = 1, y = x + 1'; echo status:$?
/tmp/rowql 'from orders | where amount = 1.'; echo status:$?
/tmp/rowql; echo status:$?
/tmp/rowql 'from orders' 'extra'; echo status:$?
sed -n '1257,1305p' rowql.go | cat -A
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
lines=p.read_text().splitlines()
inside=False
for i,l in enumerate(lines):
    if l=='func execDerive(s *deriveStage, cur *workTable) (*workTable, error) {':
        inside=True
    if inside and l.strip()=='for _, item := range s.items {':
        lines.insert(i+1, '\t\tif err := validateExprColumns(item.e, out.columns); err != nil {')
        lines.insert(i+2, '\t\t\treturn nil, err')
        lines.insert(i+3, '\t\t}')
        break
p.write_text('\n'.join(lines)+'\n')
PY
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql
/tmp/rowql -d /tmp/rowqltest 'from empty | derive x = missing + 1'; echo status:$?
/tmp/rowql 'from orders | group customer agg n = count(), total = sum(amount), avgqty = avg(qty), minamt = min(amount), maxnote = max(note) | sort customer'
/tmp/rowql -d /tmp/rowqltest 'from empty | group a agg n = count(), x = sum(missing)'; echo status:$?
/tmp/rowql 'from orders | where amount > true'; echo status:$?
/tmp/rowql 'from orders | derive x = 1 / 0, y = null + 2 | keep id,x,y | take 2'
sed -n '1385,1425p' rowql.go
grep -n 'func execGroup' rowql.go && sed -n '1340,1372p' rowql.go
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
s=p.read_text()
old='''func execGroup(s *groupStage, cur *workTable) (*workTable, error) {
\tif err := ensureColumns(&Table{Columns: cur.columns}, s.groupCols...); err != nil {
\t\treturn nil, err
\t}
'''
new='''func execGroup(s *groupStage, cur *workTable) (*workTable, error) {
\tif err := ensureColumns(&Table{Columns: cur.columns}, s.groupCols...); err != nil {
\t\treturn nil, err
\t}
\tfor _, item := range s.aggs {
\t\tif item.agg.e != nil {
\t\t\tif err := validateExprColumns(item.agg.e, cur.columns); err != nil {
\t\t\t\treturn nil, err
\t\t\t}
\t\t}
\t}
'''
if old not in s:
    raise SystemExit('group block not found')
p.write_text(s.replace(old,new,1))
PY
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql
/tmp/rowql -d /tmp/rowqltest 'from empty | group a agg n = count(), x = sum(missing)'; echo status:$?
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
lines=p.read_text().splitlines()
inside=False
for i,l in enumerate(lines):
    if l.strip()=='func execGroup(s *groupStage, cur *workTable) (*workTable, error) {':
        inside=True
    if inside and 'ensureColumns(&Table{Columns: cur.columns}, s.groupCols...)' in l:
        # insert after this if block (next two lines: return, })
        insert_at=i+3
        block=['\tfor _, item := range s.aggs {','\t\tif item.agg.e != nil {','\t\t\tif err := validateExprColumns(item.agg.e, cur.columns); err != nil {','\t\t\t\treturn nil, err','\t\t\t}','\t\t}','\t}']
        lines[insert_at:insert_at]=block
        break
p.write_text('\n'.join(lines)+'\n')
PY
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql
/tmp/rowql -d /tmp/rowqltest 'from empty | group a agg n = count(), x = sum(missing)'; echo status:$?
/tmp/rowql ''; echo status:$?
/tmp/rowql 'where id = 1'; echo status:$?
/tmp/rowql 'from nope'; echo status:$?
/tmp/rowql 'from orders | from customers'; echo status:$?
/tmp/rowql 'from orders | sort amount desc, id asc | take 3'
/tmp/rowql 'from orders | where null and true | take 1'; echo status:$?
/tmp/rowql 'from orders | derive z = not missing'; echo status:$?
mkdir -p /tmp/rowqltest2 && printf '[order date],from,val\n2020-01-01,x,1\n2020-01-02,y,2\n' > /tmp/rowqltest2/weird.csv
/tmp/rowql -d /tmp/rowqltest2 'from weird | keep [order date], [from] | take 1'
printf 'a\n' > /tmp/rowqltest2/ni.csv && printf 'a,b\n1,true\n2,false\n3,\n' > /tmp/rowqltest2/mix.csv
/tmp/rowql -d /tmp/rowqltest2 'from mix | sort b desc, a asc'
/tmp/rowql 'from orders | sort customer, customer | take 2'
sed -n '1,12p' rowql.go
grep -n 'sortRows\|sortStable' rowql.go
python3 - <<'PY'
from pathlib import Path
p=Path('rowql.go')
s=p.read_text()
s=s.replace('import (\n"errors"', 'import (\n"errors"\n"sort"', 1)
s=s.replace('sortStable(rows, less)', 'sort.SliceStable(rows, less)', 1)
p.write_text(s)
PY
/usr/local/go/bin/go build ./...
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql
/tmp/rowql 'from orders | sort amount desc, id asc | take 3'
printf '' > /tmp/rowqltest2/empty.csv && /tmp/rowql -d /tmp/rowqltest2 'from empty'
printf 'a,b\n1,2\n3\n' > /tmp/rowqltest2/bad.csv && /tmp/rowql -d /tmp/rowqltest2 'from bad'; echo status:$?
/usr/local/go/bin/go test ./... && /usr/local/go/bin/go vet ./...
mkdir -p /tmp/rowqlcheck && cd /tmp/rowqlcheck && cat > go.mod <<'EOF'
module check

go 1.25

require rowql v0.0.0
replace rowql => /app
EOF
cat > main.go <<'EOF'
package main
import (
 "errors"
 "fmt"
 "rowql"
)
func main(){
 tables:=map[string]*rowql.Table{
  "t":{Columns:[]string{"a","b"},Rows:nil},
 }
 cases:=[]struct{q string; want error}{
  {"",rowql.ErrSyntax},
  {"from t | where x=1",rowql.ErrUnknownColumn},
  {"from t | derive x=x",rowql.ErrUnknownColumn},
  {"from t | group a agg n=sum(x)",rowql.ErrUnknownColumn},
  {"from nope",rowql.ErrUnknownTable},
  {"from t | derive x=true+1",rowql.ErrType},
 }
 for _,c:=range cases{
  _,err:=rowql.Run(c.q,tables)
  if !errors.Is(err,c.want){fmt.Printf("FAIL %q: %v\n",c.q,err)} else {fmt.Printf("ok %q\n",c.q)}
 }
}
EOF
/usr/local/go/bin/go run .
cd /tmp/rowqlcheck && cat > main.go <<'EOF'
package main
import("errors";"fmt";"rowql")
func main(){
 tables:=map[string]*rowql.Table{"t":{Columns:[]string{"a","b"},Rows:[][]string{{"1","true"}}}}
 cases:=[]struct{q string; want error}{
  {"from t | derive x=true+1",rowql.ErrType},
  {"from t | where a=true",rowql.ErrType},
  {"from t | derive n = -'x'",rowql.ErrSyntax},
 }
 for _,c:=range cases{_,err:=rowql.Run(c.q,tables); if !errors.Is(err,c.want){fmt.Printf("FAIL %q: %v\n",c.q,err)} else {fmt.Printf("ok %q\n",c.q)}}
 r,err:=rowql.Run("from t | derive x = 1.50 + 2, y = [b] | keep a,x,y",tables)
 fmt.Println(err,r)
}
EOF
/usr/local/go/bin/go run .
/tmp/rowql 'from orders | group customer agg n=count(note), sumqty=sum(qty) | sort customer'
/tmp/rowql 'from orders | where note ~ "rush" | keep id,note'
/tmp/rowql 'from orders | derive x = qty % 2, y = qty / 0 | keep id,x,y | take 2'
/tmp/rowql 'from customers | derive x = active and null, y = active or null, z = not active | keep name,x,y,z'
/tmp/rowql -d /tmp/rowqltest2 'from weird'
printf 'order date,from,val\n2020-01-01,x,1\n2020-01-02,y,2\n' > /tmp/rowqltest2/order_date.csv
/tmp/rowql -d /tmp/rowqltest2 'from [order_date] | keep [order date], [from] | take 1'
printf 'a,b\n' > /tmp/rowqltest2/twocol.csv && /tmp/rowql -d /tmp/rowqltest2 'from twocol | drop a,b'
rm -f /tmp/rowqltest2/bad.csv /tmp/rowqltest2/weird.csv /tmp/rowqltest2/ni.csv /tmp/rowqltest2/empty.csv /tmp/rowqltest2/mix.csv
/tmp/rowql -d /tmp/rowqltest2 'from [order_date] | keep [order date], [from] | take 1'
/tmp/rowql -d /tmp/rowqltest2 'from twocol | drop a,b'
/usr/local/go/bin/gofmt -w rowql.go cmd/rowql/main.go
cd /app && /usr/local/go/bin/go build ./... && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql && /usr/local/go/bin/go test ./... && /usr/local/go/bin/go vet ./...
/tmp/rowql 'from orders | group customer agg n = count(), spent = sum(amount) | sort spent desc'
cd /app && /usr/local/go/bin/gofmt -w rowql.go cmd/rowql/main.go
cd /app && /usr/local/go/bin/go build ./... && /usr/local/go/bin/go test ./... && /usr/local/go/bin/go vet ./...
cd /app && /usr/local/go/bin/go build -o /tmp/rowql ./cmd/rowql && /tmp/rowql 'from orders | group customer agg n = count(), spent = sum(amount) | sort spent desc'
find /app -maxdepth 3 -type f -print | sort
