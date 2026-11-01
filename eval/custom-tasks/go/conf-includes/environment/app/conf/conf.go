// Package conf parses the KVC configuration format: "key = value" lines
// grouped into [sections], with # comments and optionally quoted values.
package conf

import (
	"bufio"
	"fmt"
	"io"
	"strings"
)

// Parse reads a KVC document and returns its flattened key/value pairs.
// Keys inside a [section] are returned as "section.key".
func Parse(r io.Reader) (map[string]string, error) {
	out := make(map[string]string)
	sc := bufio.NewScanner(r)
	section := ""
	n := 0
	for sc.Scan() {
		n++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "[") {
			if !strings.HasSuffix(line, "]") || !validName(line[1:len(line)-1]) {
				return nil, fmt.Errorf("conf: line %d: bad section header", n)
			}
			section = line[1 : len(line)-1]
			continue
		}
		eq := strings.IndexByte(line, '=')
		if eq < 0 {
			return nil, fmt.Errorf("conf: line %d: expected key = value", n)
		}
		key := strings.TrimSpace(line[:eq])
		if !validName(key) {
			return nil, fmt.Errorf("conf: line %d: bad key", n)
		}
		val := strings.TrimSpace(line[eq+1:])
		if strings.HasPrefix(val, `"`) {
			var err error
			val, err = unquote(val, n)
			if err != nil {
				return nil, err
			}
		}
		if section != "" {
			key = section + "." + key
		}
		out[key] = val
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// validName reports whether s is a non-empty run of [A-Za-z0-9_.-].
func validName(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9', c == '_', c == '.', c == '-':
		default:
			return false
		}
	}
	return true
}

// unquote decodes a value that starts with a double quote.
func unquote(s string, line int) (string, error) {
	var sb strings.Builder
	i := 1
	for i < len(s) {
		c := s[i]
		switch c {
		case '\\':
			if i+1 >= len(s) {
				return "", fmt.Errorf("conf: line %d: bad escape", line)
			}
			switch s[i+1] {
			case '"':
				sb.WriteByte('"')
			case '\\':
				sb.WriteByte('\\')
			case 'n':
				sb.WriteByte('\n')
			case 't':
				sb.WriteByte('\t')
			default:
				return "", fmt.Errorf("conf: line %d: bad escape", line)
			}
			i += 2
		case '"':
			if strings.TrimSpace(s[i+1:]) != "" {
				return "", fmt.Errorf("conf: line %d: trailing characters after quoted value", line)
			}
			return sb.String(), nil
		default:
			sb.WriteByte(c)
			i++
		}
	}
	return "", fmt.Errorf("conf: line %d: unterminated quoted value", line)
}
