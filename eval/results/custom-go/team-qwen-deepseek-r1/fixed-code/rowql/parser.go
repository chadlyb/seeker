package rowql

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// AST types for expressions
type Expr interface{}

type OrExpr struct{ Left, Right Expr }
type AndExpr struct{ Left, Right Expr }
type NotExpr struct{ Operand Expr }
type CompareExpr struct{ Op string; Left, Right Expr }
type ArithExpr struct{ Op string; Left, Right Expr }
type UnaryMinusExpr struct{ Operand Expr }
type NumberLit struct{ Val float64 }
type StringLit struct{ Val string }
type BoolLit struct{ Val bool }
type NullLit struct{}
type ColRef struct{ Name string }

// AST types for stages
type Stage interface{}

type FromStage struct{ TableName string }
type WhereStage struct{ Expr Expr }
type KeepStage struct{ Columns []string }
type DropStage struct{ Columns []string }
type DeriveItem struct{ Name string; Expr Expr }
type DeriveStage struct{ Items []DeriveItem }
type SortKey struct{ Column string; Desc bool }
type SortStage struct{ Keys []SortKey }
type TakeStage struct{ N int }
type SkipStage struct{ N int }
type AggItem struct{ Name, Func string; Expr Expr }
type GroupStage struct{ GroupCols []string; Aggs []AggItem }

type parser struct {
	tokens []Token
	pos    int
}

func (p *parser) peek() Token {
	if p.pos >= len(p.tokens) {
		return Token{Type: TokEOF}
	}
	return p.tokens[p.pos]
}

func (p *parser) next() Token {
	t := p.peek()
	p.pos++
	return t
}

func (p *parser) expect(t TokenType) error {
	tok := p.next()
	if tok.Type != t {
		return fmt.Errorf("%w: expected token %d got %d", ErrSyntax, t, tok.Type)
	}
	return nil
}

func (p *parser) parseName() (string, error) {
	tok := p.peek()
	if tok.Type == TokIdent {
		p.next()
		return tok.Value, nil
	}
	if tok.Type == TokBracketName {
		p.next()
		return tok.Value, nil
	}
	return "", fmt.Errorf("%w: expected name, got token type %d", ErrSyntax, tok.Type)
}

func parseQuery(tokens []Token) ([]Stage, error) {
	p := &parser{tokens: tokens}
	if p.peek().Type == TokEOF {
		return nil, fmt.Errorf("%w: empty query", ErrSyntax)
	}
	// First stage must be 'from'
	if p.peek().Type != TokFrom {
		return nil, fmt.Errorf("%w: first stage must be from", ErrSyntax)
	}
	p.next() // consume 'from'
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	stages := []Stage{&FromStage{TableName: name}}

	for p.peek().Type == TokPipe {
		p.next() // consume '|'
		s, err := p.parseSubsequentStage()
		if err != nil {
			return nil, err
		}
		stages = append(stages, s)
	}

	if p.peek().Type != TokEOF {
		return nil, fmt.Errorf("%w: trailing tokens after stage", ErrSyntax)
	}

	return stages, nil
}

func (p *parser) parseSubsequentStage() (Stage, error) {
	switch p.peek().Type {
	case TokFrom:
		return nil, fmt.Errorf("%w: from cannot appear again", ErrSyntax)
	case TokWhere:
		return p.parseWhere()
	case TokKeep:
		return p.parseKeep()
	case TokDrop:
		return p.parseDrop()
	case TokDerive:
		return p.parseDerive()
	case TokSort:
		return p.parseSort()
	case TokTake:
		return p.parseTake()
	case TokSkip:
		return p.parseSkip()
	case TokGroup:
		return p.parseGroup()
	default:
		return nil, fmt.Errorf("%w: unknown stage keyword", ErrSyntax)
	}
}

func (p *parser) parseWhere() (Stage, error) {
	p.next() // consume 'where'
	expr, err := p.parseExpr()
	if err != nil {
		return nil, err
	}
	return &WhereStage{Expr: expr}, nil
}

func (p *parser) parseKeep() (Stage, error) {
	p.next() // consume 'keep'
	cols := []string{}
	seen := map[string]bool{}
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	if seen[name] {
		return nil, fmt.Errorf("%w: duplicate column %q in keep list", ErrSyntax, name)
	}
	seen[name] = true
	cols = append(cols, name)
	for p.peek().Type == TokComma {
		p.next()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if seen[name] {
			return nil, fmt.Errorf("%w: duplicate column %q in keep list", ErrSyntax, name)
		}
		seen[name] = true
		cols = append(cols, name)
	}
	return &KeepStage{Columns: cols}, nil
}

func (p *parser) parseDrop() (Stage, error) {
	p.next() // consume 'drop'
	cols := []string{}
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	cols = append(cols, name)
	for p.peek().Type == TokComma {
		p.next()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		cols = append(cols, name)
	}
	return &DropStage{Columns: cols}, nil
}

func (p *parser) parseDerive() (Stage, error) {
	p.next() // consume 'derive'
	items := []DeriveItem{}
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	if err := p.expect(TokEq); err != nil {
		return nil, err
	}
	expr, err := p.parseExpr()
	if err != nil {
		return nil, err
	}
	items = append(items, DeriveItem{Name: name, Expr: expr})
	for p.peek().Type == TokComma {
		p.next()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if err := p.expect(TokEq); err != nil {
			return nil, err
		}
		expr, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		items = append(items, DeriveItem{Name: name, Expr: expr})
	}
	return &DeriveStage{Items: items}, nil
}

func (p *parser) parseSort() (Stage, error) {
	p.next() // consume 'sort'
	keys := []SortKey{}
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	desc := false
	t := p.peek()
	if t.Type == TokAsc {
		p.next()
	} else if t.Type == TokDesc {
		p.next()
		desc = true
	}
	keys = append(keys, SortKey{Column: name, Desc: desc})
	for p.peek().Type == TokComma {
		p.next()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		desc := false
		t := p.peek()
		if t.Type == TokAsc {
			p.next()
		} else if t.Type == TokDesc {
			p.next()
			desc = true
		}
		keys = append(keys, SortKey{Column: name, Desc: desc})
	}
	return &SortStage{Keys: keys}, nil
}

func (p *parser) parseTake() (Stage, error) {
	p.next() // consume 'take'
	t := p.peek()
	if t.Type != TokNumber {
		return nil, fmt.Errorf("%w: take requires an integer argument", ErrSyntax)
	}
	if strings.ContainsRune(t.Value, '.') {
		return nil, fmt.Errorf("%w: take requires an integer argument", ErrSyntax)
	}
	n, err := strconv.ParseInt(t.Value, 10, 64)
	if err != nil {
		if ne, ok := err.(*strconv.NumError); ok && ne.Err == strconv.ErrRange {
			n = math.MaxInt
		} else {
			return nil, fmt.Errorf("%w: take requires an integer argument", ErrSyntax)
		}
	}
	p.next()
	return &TakeStage{N: int(n)}, nil
}

func (p *parser) parseSkip() (Stage, error) {
	p.next() // consume 'skip'
	t := p.peek()
	if t.Type != TokNumber {
		return nil, fmt.Errorf("%w: skip requires an integer argument", ErrSyntax)
	}
	if strings.ContainsRune(t.Value, '.') {
		return nil, fmt.Errorf("%w: skip requires an integer argument", ErrSyntax)
	}
	n, err := strconv.ParseInt(t.Value, 10, 64)
	if err != nil {
		if ne, ok := err.(*strconv.NumError); ok && ne.Err == strconv.ErrRange {
			n = math.MaxInt
		} else {
			return nil, fmt.Errorf("%w: skip requires an integer argument", ErrSyntax)
		}
	}
	p.next()
	return &SkipStage{N: int(n)}, nil
}

func (p *parser) parseGroup() (Stage, error) {
	p.next() // consume 'group'
	groupCols := []string{}
	name, err := p.parseName()
	if err != nil {
		return nil, err
	}
	groupCols = append(groupCols, name)
	for p.peek().Type == TokComma {
		p.next()
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		groupCols = append(groupCols, name)
	}
	if err := p.expect(TokAgg); err != nil {
		return nil, err
	}
	ags := []AggItem{}
	for {
		name, err := p.parseName()
		if err != nil {
			return nil, err
		}
		if err := p.expect(TokEq); err != nil {
			return nil, err
		}
		agg, err := p.parseAgg()
		if err != nil {
			return nil, err
		}
		agg.Name = name
		ags = append(ags, agg)
		if p.peek().Type == TokComma {
			p.next()
		} else {
			break
		}
	}
	return &GroupStage{GroupCols: groupCols, Aggs: ags}, nil
}

func (p *parser) parseAgg() (AggItem, error) {
	t := p.peek()
	switch t.Type {
	case TokCount:
		p.next()
		if err := p.expect(TokLParen); err != nil {
			return AggItem{}, err
		}
		if p.peek().Type == TokRParen {
			p.next()
			return AggItem{Func: "count"}, nil
		}
		expr, err := p.parseExpr()
		if err != nil {
			return AggItem{}, err
		}
		if err := p.expect(TokRParen); err != nil {
			return AggItem{}, err
		}
		return AggItem{Func: "count", Expr: expr}, nil
	case TokSum, TokAvg, TokMin, TokMax:
		p.next()
		if err := p.expect(TokLParen); err != nil {
			return AggItem{}, err
		}
		expr, err := p.parseExpr()
		if err != nil {
			return AggItem{}, err
		}
		if err := p.expect(TokRParen); err != nil {
			return AggItem{}, err
		}
		fn := ""
		switch t.Type {
		case TokSum:
			fn = "sum"
		case TokAvg:
			fn = "avg"
		case TokMin:
			fn = "min"
		case TokMax:
			fn = "max"
		}
		return AggItem{Func: fn, Expr: expr}, nil
	default:
		return AggItem{}, fmt.Errorf("%w: unknown aggregate function", ErrSyntax)
	}
}

// Expression parsing (precedence from low to high):
// 1. or
// 2. and
// 3. not (prefix)
// 4. comparison: = != < <= > >= ~
// 5. + -
// 6. * / %
// 7. unary -
// 8. primary

func (p *parser) parseExpr() (Expr, error) {
	return p.parseOr()
}

func (p *parser) parseOr() (Expr, error) {
	left, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for p.peek().Type == TokOr {
		p.next()
		right, err := p.parseAnd()
		if err != nil {
			return nil, err
		}
		left = &OrExpr{Left: left, Right: right}
	}
	return left, nil
}

func (p *parser) parseAnd() (Expr, error) {
	left, err := p.parseNot()
	if err != nil {
		return nil, err
	}
	for p.peek().Type == TokAnd {
		p.next()
		right, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		left = &AndExpr{Left: left, Right: right}
	}
	return left, nil
}

func (p *parser) parseNot() (Expr, error) {
	if p.peek().Type == TokNot {
		p.next()
		operand, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		return &NotExpr{Operand: operand}, nil
	}
	return p.parseComparison()
}

func (p *parser) parseComparison() (Expr, error) {
	left, err := p.parseAddSub()
	if err != nil {
		return nil, err
	}
	for {
		t := p.peek()
		var op string
		switch t.Type {
		case TokEq:
			op = "="
		case TokNeq:
			op = "!="
		case TokLt:
			op = "<"
		case TokLe:
			op = "<="
		case TokGt:
			op = ">"
		case TokGe:
			op = ">="
		case TokTilde:
			op = "~"
		default:
			return left, nil
		}
		p.next()
		right, err := p.parseAddSub()
		if err != nil {
			return nil, err
		}
		left = &CompareExpr{Op: op, Left: left, Right: right}
	}
}

func (p *parser) parseAddSub() (Expr, error) {
	left, err := p.parseMulDiv()
	if err != nil {
		return nil, err
	}
	for {
		t := p.peek()
		if t.Type == TokPlus || t.Type == TokMinus {
			p.next()
			right, err := p.parseMulDiv()
			if err != nil {
				return nil, err
			}
			op := "+"
			if t.Type == TokMinus {
				op = "-"
			}
			left = &ArithExpr{Op: op, Left: left, Right: right}
		} else {
			break
		}
	}
	return left, nil
}

func (p *parser) parseMulDiv() (Expr, error) {
	left, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	for {
		t := p.peek()
		if t.Type == TokStar || t.Type == TokSlash || t.Type == TokPercent {
			p.next()
			right, err := p.parseUnary()
			if err != nil {
				return nil, err
			}
			op := ""
			switch t.Type {
			case TokStar:
				op = "*"
			case TokSlash:
				op = "/"
			case TokPercent:
				op = "%"
			}
			left = &ArithExpr{Op: op, Left: left, Right: right}
		} else {
			break
		}
	}
	return left, nil
}

func (p *parser) parseUnary() (Expr, error) {
	if p.peek().Type == TokMinus {
		p.next()
		operand, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &UnaryMinusExpr{Operand: operand}, nil
	}
	return p.parsePrimary()
}

func (p *parser) parsePrimary() (Expr, error) {
	t := p.peek()
	switch t.Type {
	case TokNumber:
		p.next()
		f, err := strconv.ParseFloat(t.Value, 64)
		if err != nil {
			return nil, fmt.Errorf("%w: bad number literal", ErrSyntax)
		}
		return &NumberLit{Val: f}, nil
	case TokString:
		p.next()
		return &StringLit{Val: t.Value}, nil
	case TokTrue:
		p.next()
		return &BoolLit{Val: true}, nil
	case TokFalse:
		p.next()
		return &BoolLit{Val: false}, nil
	case TokNull:
		p.next()
		return &NullLit{}, nil
	case TokIdent:
		p.next()
		return &ColRef{Name: t.Value}, nil
	case TokBracketName:
		p.next()
		return &ColRef{Name: t.Value}, nil
	case TokLParen:
		p.next()
		expr, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if err := p.expect(TokRParen); err != nil {
			return nil, err
		}
		return expr, nil
	default:
		return nil, fmt.Errorf("%w: unexpected token in expression", ErrSyntax)
	}
}
