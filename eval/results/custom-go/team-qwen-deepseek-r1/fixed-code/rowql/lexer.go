package rowql

import (
	"errors"
	"fmt"
	"strings"
)

type TokenType int

const (
	TokEOF TokenType = iota
	TokIdent
	TokBracketName
	TokNumber
	TokString
	// Keywords
	TokFrom
	TokWhere
	TokKeep
	TokDrop
	TokDerive
	TokSort
	TokAsc
	TokDesc
	TokTake
	TokSkip
	TokGroup
	TokAgg
	TokCount
	TokSum
	TokAvg
	TokMin
	TokMax
	TokAnd
	TokOr
	TokNot
	TokTrue
	TokFalse
	TokNull
	// Operators
	TokPipe
	TokComma
	TokLParen
	TokRParen
	TokEq
	TokNeq
	TokLt
	TokLe
	TokGt
	TokGe
	TokPlus
	TokMinus
	TokStar
	TokSlash
	TokPercent
	TokTilde
)

type Token struct {
	Type  TokenType
	Value string
}

var keyWords = map[string]TokenType{
	"from": TokFrom, "where": TokWhere, "keep": TokKeep, "drop": TokDrop,
	"derive": TokDerive, "sort": TokSort, "asc": TokAsc, "desc": TokDesc,
	"take": TokTake, "skip": TokSkip, "group": TokGroup, "agg": TokAgg,
	"count": TokCount, "sum": TokSum, "avg": TokAvg, "min": TokMin, "max": TokMax,
	"and": TokAnd, "or": TokOr, "not": TokNot,
	"true": TokTrue, "false": TokFalse, "null": TokNull,
}

func lex(input string) ([]Token, error) {
	var tokens []Token
	i := 0
	for i < len(input) {
		c := input[i]
		// Skip whitespace
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		// Bracket name
		if c == '[' {
			end := i + 1
			for end < len(input) && input[end] != ']' {
				end++
			}
			if end >= len(input) {
				return nil, fmt.Errorf("%w: unterminated bracket name", ErrSyntax)
			}
			content := input[i+1 : end]
			if len(content) == 0 {
				return nil, fmt.Errorf("%w: empty bracket name", ErrSyntax)
			}
			tokens = append(tokens, Token{Type: TokBracketName, Value: content})
			i = end + 1
			continue
		}
		// Identifier or keyword
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' {
			start := i
			for i < len(input) && ((input[i] >= 'A' && input[i] <= 'Z') || (input[i] >= 'a' && input[i] <= 'z') || (input[i] >= '0' && input[i] <= '9') || input[i] == '_') {
				i++
			}
			word := input[start:i]
			if kw, ok := keyWords[word]; ok {
				tokens = append(tokens, Token{Type: kw, Value: word})
			} else {
				tokens = append(tokens, Token{Type: TokIdent, Value: word})
			}
			continue
		}
		// Number
		if c >= '0' && c <= '9' {
			start := i
			for i < len(input) && input[i] >= '0' && input[i] <= '9' {
				i++
			}
			if i < len(input) && input[i] == '.' {
				dotPos := i
				i++
				if i >= len(input) || input[i] < '0' || input[i] > '9' {
					i = dotPos
					// The dot might be a separate issue; treat as just digits
				} else {
					for i < len(input) && input[i] >= '0' && input[i] <= '9' {
						i++
					}
				}
			}
			tokens = append(tokens, Token{Type: TokNumber, Value: input[start:i]})
			continue
		}
		// String literal
		if c == '"' {
			i++
			var sb strings.Builder
			terminated := false
			for i < len(input) {
				if input[i] == '"' {
					terminated = true
					i++
					break
				}
				if input[i] == '\\' {
					i++
					if i >= len(input) {
						break
					}
					if input[i] == '"' || input[i] == '\\' {
						sb.WriteByte(input[i])
						i++
					} else {
						return nil, fmt.Errorf("%w: invalid escape in string", ErrSyntax)
					}
				} else {
					sb.WriteByte(input[i])
					i++
				}
			}
			if !terminated {
				return nil, fmt.Errorf("%w: unterminated string", ErrSyntax)
			}
			tokens = append(tokens, Token{Type: TokString, Value: sb.String()})
			continue
		}
		// Multi-char operators
		if c == '!' && i+1 < len(input) && input[i+1] == '=' {
			tokens = append(tokens, Token{Type: TokNeq})
			i += 2
			continue
		}
		if c == '<' && i+1 < len(input) && input[i+1] == '=' {
			tokens = append(tokens, Token{Type: TokLe})
			i += 2
			continue
		}
		if c == '>' && i+1 < len(input) && input[i+1] == '=' {
			tokens = append(tokens, Token{Type: TokGe})
			i += 2
			continue
		}
		// Single-char operators
		switch c {
		case '|':
			tokens = append(tokens, Token{Type: TokPipe})
		case ',':
			tokens = append(tokens, Token{Type: TokComma})
		case '(':
			tokens = append(tokens, Token{Type: TokLParen})
		case ')':
			tokens = append(tokens, Token{Type: TokRParen})
		case '=':
			tokens = append(tokens, Token{Type: TokEq})
		case '<':
			tokens = append(tokens, Token{Type: TokLt})
		case '>':
			tokens = append(tokens, Token{Type: TokGt})
		case '+':
			tokens = append(tokens, Token{Type: TokPlus})
		case '-':
			tokens = append(tokens, Token{Type: TokMinus})
		case '*':
			tokens = append(tokens, Token{Type: TokStar})
		case '/':
			tokens = append(tokens, Token{Type: TokSlash})
		case '%':
			tokens = append(tokens, Token{Type: TokPercent})
		case '~':
			tokens = append(tokens, Token{Type: TokTilde})
		default:
			return nil, fmt.Errorf("%w: unexpected character %q", ErrSyntax, string(c))
		}
		i++
	}
	tokens = append(tokens, Token{Type: TokEOF})
	return tokens, nil
}

var _ = errors.New
