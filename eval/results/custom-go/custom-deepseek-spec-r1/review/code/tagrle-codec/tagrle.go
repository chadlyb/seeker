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

const hexDigits = "0123456789ABCDEF"

func Encode(data []byte) string {
	if len(data) == 0 {
		return ""
	}

	var out []byte
	for i := 0; i < len(data); {
		j := i + 1
		for j < len(data) && data[j] == data[i] {
			j++
		}
		n := j - i
		b := data[i]

		for n >= 4 {
			run := n
			if run > 999 {
				run = 999
			}
			out = append(out, '~')
			for _, c := range fmt.Sprintf("%d", run) {
				out = append(out, byte(c))
			}
			out = append(out, ':')
			out = append(out, hexDigits[b>>4], hexDigits[b&0x0f])
			n -= run
		}

		for k := 0; k < n; k++ {
			if b >= 0x21 && b <= 0x7e && b != '~' && b != '%' {
				out = append(out, b)
			} else {
				out = append(out, '%')
				out = append(out, hexDigits[b>>4], hexDigits[b&0x0f])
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
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	default:
		return 0, false
	}
}

func Decode(s string) ([]byte, error) {
	var out []byte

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
			start := i
			i++
			if i >= len(s) {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}

			countStart := i
			digits := 0
			for i < len(s) && s[i] >= '0' && s[i] <= '9' {
				digits++
				if digits > 3 {
					return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
				}
				i++
			}

			if digits == 0 {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}
			if s[countStart] == '0' {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}
			if i >= len(s) || s[i] != ':' {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}
			i++

			if i+1 >= len(s) {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}
			hi, ok1 := hexVal(s[i])
			lo, ok2 := hexVal(s[i+1])
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}

			count := int(s[countStart] - '0')
			for k := countStart + 1; k < countStart+digits; k++ {
				count = count*10 + int(s[k]-'0')
			}
			if count < 4 {
				return nil, fmt.Errorf("%w at offset %d", ErrBadRun, start)
			}

			b := hi<<4 | lo
			for k := 0; k < count; k++ {
				out = append(out, b)
			}
			i += 2

		default:
			if c < 0x21 || c > 0x7e {
				return nil, fmt.Errorf("%w at offset %d", ErrBadLiteral, i)
			}
			out = append(out, c)
			i++
		}
	}

	return out, nil
}
