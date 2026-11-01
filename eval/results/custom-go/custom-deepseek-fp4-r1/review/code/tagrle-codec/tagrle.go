package tagrle

import (
	"errors"
	"fmt"
)

var (
	ErrBadEscape  = errors.New("tagrle: bad escape")
	ErrBadRun     = errors.New("tagrle: bad run")
	ErrBadLiteral = errors.New("tagrle: bad literal")
)

const hexUpper = "0123456789ABCDEF"

func appendEscape(dst []byte, b byte) []byte {
	dst = append(dst, '%')
	dst = append(dst, hexUpper[b>>4], hexUpper[b&0x0f])
	return dst
}

func appendRun(dst []byte, n int, b byte) []byte {
	dst = append(dst, '~')
	dst = append(dst, fmt.Sprintf("%d", n)...)
	dst = append(dst, ':')
	dst = append(dst, hexUpper[b>>4], hexUpper[b&0x0f])
	return dst
}

func Encode(data []byte) string {
	out := make([]byte, 0, len(data))
	for i := 0; i < len(data); {
		j := i + 1
		for j < len(data) && data[j] == data[i] {
			j++
		}
		n := j - i
		b := data[i]
		if n >= 4 {
			for n >= 4 {
				chunk := n
				if chunk > 999 {
					chunk = 999
				}
				out = appendRun(out, chunk, b)
				n -= chunk
			}
		}
		for k := 0; k < n; k++ {
			if b >= 0x21 && b <= 0x7e && b != '~' && b != '%' {
				out = append(out, b)
			} else {
				out = appendEscape(out, b)
			}
		}
		i = j
	}
	return string(out)
}

func hexVal(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	}
	return 0, false
}

func Decode(s string) ([]byte, error) {
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s); {
		c := s[i]
		switch {
		case c == '%':
			if i+2 >= len(s) {
				return nil, fmt.Errorf("%w at offset %d", ErrBadEscape, i)
			}
			hi, ok1 := hexVal(s[i+1])
			lo, ok2 := hexVal(s[i+2])
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("%w at offset %d", ErrBadEscape, i)
			}
			out = append(out, hi<<4|lo)
			i += 3
		case c == '~':
			if i+3 >= len(s) {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, i)
			}
			j := i + 1
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				j++
			}
			digits := j - (i + 1)
			if digits < 1 || digits > 3 || j >= len(s) || s[j] != ':' || j+2 >= len(s) {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, i)
			}
			if s[i+1] == '0' {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, i)
			}
			n := 0
			for k := i + 1; k < j; k++ {
				n = n*10 + int(s[k]-'0')
			}
			if n < 4 {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, i)
			}
			hi, ok1 := hexVal(s[j+1])
			lo, ok2 := hexVal(s[j+2])
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, i)
			}
			for k := 0; k < n; k++ {
				out = append(out, hi<<4|lo)
			}
			i = j + 3
		default:
			if c >= 0x21 && c <= 0x7e {
				out = append(out, c)
				i++
			} else {
				return nil, fmt.Errorf("%w at offset %d", ErrBadLiteral, i)
			}
		}
	}
	return out, nil
}
