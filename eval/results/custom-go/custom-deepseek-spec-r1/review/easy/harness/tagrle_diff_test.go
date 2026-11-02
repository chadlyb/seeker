package tagrle_test

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand"
	"testing"
	"time"

	"tagrle"
	"tagrle/ref"
)

var cases int64

func cmpDecode(t *testing.T, s string) {
	t.Helper()
	cases++
	a, ea := tagrle.Decode(s)
	b, eb := ref.Decode(s)
	if (ea == nil) != (eb == nil) || (ea != nil && ea.Error() != eb.Error()) {
		t.Fatalf("Decode(%q): agent err %v, ref err %v", s, ea, eb)
	}
	if !bytes.Equal(a, b) {
		t.Fatalf("Decode(%q): agent %q, ref %q", s, a, b)
	}
	if ea != nil {
		if a != nil {
			t.Fatalf("Decode(%q): non-nil slice with error", s)
		}
		n := 0
		for _, sentinel := range []error{tagrle.ErrBadEscape, tagrle.ErrBadRun, tagrle.ErrBadLiteral} {
			if errors.Is(ea, sentinel) {
				n++
			}
		}
		if n != 1 {
			t.Fatalf("Decode(%q): err %v matches %d sentinels", s, ea, n)
		}
	}
}

func cmpEncode(t *testing.T, in []byte) {
	t.Helper()
	cases++
	orig := append([]byte(nil), in...)
	a := tagrle.Encode(in)
	if !bytes.Equal(orig, in) {
		t.Fatalf("Encode mutated input")
	}
	if b := ref.Encode(in); a != b {
		t.Fatalf("Encode(%d bytes %q...): agent %.80q ref %.80q", len(in), in[:min(len(in), 20)], a, b)
	}
	back, err := tagrle.Decode(a)
	if err != nil || !bytes.Equal(back, in) {
		t.Fatalf("round trip failed for %q: %v", in, err)
	}
}

// walk visits every string over alphabet with length 0..maxLen.
func walk(alphabet string, maxLen int, f func(string)) {
	buf := make([]byte, 0, maxLen)
	var rec func()
	rec = func() {
		f(string(buf))
		if len(buf) == maxLen {
			return
		}
		for i := 0; i < len(alphabet); i++ {
			buf = append(buf, alphabet[i])
			rec()
			buf = buf[:len(buf)-1]
		}
	}
	rec()
}

func TestExhaustiveDecodeSmallAlphabets(t *testing.T) {
	walk("~%:0149AFafg \x7f\x80", 6, func(s string) { cmpDecode(t, s) })
	walk("~:49A", 9, func(s string) { cmpDecode(t, s) })
	t.Logf("cases so far %d", cases)
}

func TestExhaustiveDecodeBytes(t *testing.T) {
	for a := 0; a < 256; a++ {
		cmpDecode(t, string([]byte{byte(a)}))
		for b := 0; b < 256; b++ {
			x, y := byte(a), byte(b)
			cmpDecode(t, string([]byte{x, y}))
			cmpDecode(t, string([]byte{'%', x, y}))
			cmpDecode(t, string([]byte{'q', '%', x, y, 'z'}))
			cmpDecode(t, string([]byte{'~', '4', ':', x, y}))
			cmpDecode(t, string([]byte{'~', x, ':', y, '1'}))
			cmpDecode(t, string([]byte{'~', '5', x, y, '1', '1'}))
		}
	}
}

func TestAllCounts(t *testing.T) {
	for n := 0; n <= 1100; n++ {
		for _, f := range []string{"~%d:41", "~%d:7e", "x~%d:4", "x~%d:", "x~%d", "~0%d:41", "~%d:41~", "~%d:41 ", "~%d-41", "~%d:GG"} {
			cmpDecode(t, fmt.Sprintf(f, n))
		}
	}
}

func TestEncodeAllRunsAllBytes(t *testing.T) {
	for b := 0; b < 256; b++ {
		for n := 0; n <= 3100; n += 1 + 0*b {
			if n > 30 && n%997 > 12 && n%999 > 12 {
				continue
			}
			cmpEncode(t, bytes.Repeat([]byte{byte(b)}, n))
		}
	}
}

func TestEncodeExhaustiveSmall(t *testing.T) {
	walk("a~% \xff", 9, func(s string) { cmpEncode(t, []byte(s)) })
	for a := 0; a < 256; a++ {
		for b := 0; b < 256; b++ {
			cmpEncode(t, []byte{byte(a), byte(b)})
		}
	}
}

func TestEncodeRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for it := 0; it < 200000; it++ {
		var buf []byte
		for s := rng.Intn(12); s > 0; s-- {
			n := rng.Intn(7) + 1
			switch rng.Intn(40) {
			case 0:
				n = 995 + rng.Intn(12)
			case 1:
				n = 1995 + rng.Intn(12)
			}
			buf = append(buf, bytes.Repeat([]byte{byte(rng.Intn(256))}, n)...)
		}
		cmpEncode(t, buf)
	}
}

func TestDecodeRandomMutations(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	seeds := []string{"~999:7E%20abc", "a~4:61b%7e~10:FF", "%41%42~5:00", "~123:aB~4:41xyz"}
	for it := 0; it < 2000000; it++ {
		b := []byte(seeds[rng.Intn(len(seeds))])
		for k := rng.Intn(4); k > 0; k-- {
			p := rng.Intn(len(b))
			switch rng.Intn(3) {
			case 0:
				b[p] = "~%:0123456789abcdefABCDEFgG \n\x7f\x80"[rng.Intn(31)]
			case 1:
				b = append(b[:p], b[p+1:]...)
				if len(b) == 0 {
					b = []byte{'~'}
				}
			case 2:
				b = b[:p+1]
			}
		}
		cmpDecode(t, string(b))
	}
}

func TestSpecTableAndNilness(t *testing.T) {
	for _, tc := range [][2]string{{"hello", "hello"}, {"aaaa", "~4:61"}, {"aaa", "aaa"}, {"~~~~~", "~5:7E"}, {"~~", "%7E%7E"}, {"a b", "a%20b"}, {"aaaab~~~~  cc", "~4:61b~4:7E%20%20cc"}} {
		if got := tagrle.Encode([]byte(tc[0])); got != tc[1] {
			t.Errorf("%q: %q", tc[0], got)
		}
	}
	a, ea := tagrle.Decode("")
	r, er := ref.Decode("")
	t.Logf("Decode(\"\"): agent nil=%v len=%d err=%v; ref nil=%v len=%d err=%v", a == nil, len(a), ea, r == nil, len(r), er)
}

func TestPerformance(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   []byte
	}{
		{"64MiB one byte", bytes.Repeat([]byte{'x'}, 64<<20)},
		{"16MiB alternating", bytes.Repeat([]byte{'a', 'b'}, 8<<20)},
		{"16MiB runs of 4", bytes.Repeat([]byte("aaaabbbb"), 2<<20)},
	} {
		s := time.Now()
		e := tagrle.Encode(tc.in)
		d1 := time.Since(s)
		s = time.Now()
		eR := ref.Encode(tc.in)
		d1R := time.Since(s)
		s = time.Now()
		_, err := tagrle.Decode(e)
		d2 := time.Since(s)
		s = time.Now()
		_, _ = ref.Decode(eR)
		d2R := time.Since(s)
		t.Logf("%s: encode agent %v ref %v; decode agent %v ref %v err=%v", tc.name, d1, d1R, d2, d2R, err)
	}
}

func FuzzDiffDecode(f *testing.F) {
	f.Add("~999:7E%20abc")
	f.Add("%4")
	f.Fuzz(func(t *testing.T, s string) { cmpDecode(t, s) })
}

func FuzzDiffEncode(f *testing.F) {
	f.Add([]byte("aaaab~~~~  cc"))
	f.Fuzz(func(t *testing.T, b []byte) { cmpEncode(t, b) })
}
