// Break tests for tagrle-codec. The oracles below derive from instruction.md,
// not from the code under test. "tagrle/refimpl" holds the reference solution,
// extracted by run_break.sh, for a second differential check.
package tagrle_test

import (
	"bytes"
	"fmt"
	"math/rand"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"tagrle"
	ref "tagrle/refimpl"
)

func oracleEncode(data []byte) string {
	var sb strings.Builder
	single := func(b byte) {
		if b >= 0x21 && b <= 0x7E && b != '~' && b != '%' {
			sb.WriteByte(b)
		} else {
			fmt.Fprintf(&sb, "%%%02X", b)
		}
	}
	for i := 0; i < len(data); {
		j := i
		for j < len(data) && data[j] == data[i] {
			j++
		}
		n := j - i
		for n > 999 {
			fmt.Fprintf(&sb, "~999:%02X", data[i])
			n -= 999
		}
		if n >= 4 {
			fmt.Fprintf(&sb, "~%d:%02X", n, data[i])
		} else {
			for k := 0; k < n; k++ {
				single(data[i])
			}
		}
		i = j
	}
	return sb.String()
}

var (
	escRe = regexp.MustCompile(`^%[0-9A-Fa-f]{2}`)
	runRe = regexp.MustCompile(`^~([1-9][0-9]{0,2}):([0-9A-Fa-f]{2})`)
)

func oracleDecode(s string) ([]byte, string) {
	out := []byte{}
	for i := 0; i < len(s); {
		switch c := s[i]; {
		case c == '%':
			if !escRe.MatchString(s[i:]) {
				return nil, fmt.Sprintf("tagrle: bad escape at offset %d", i)
			}
			v, _ := strconv.ParseUint(s[i+1:i+3], 16, 8)
			out = append(out, byte(v))
			i += 3
		case c == '~':
			m := runRe.FindStringSubmatch(s[i:])
			if m == nil {
				return nil, fmt.Sprintf("tagrle: bad run at offset %d", i)
			}
			n, _ := strconv.Atoi(m[1])
			if n < 4 {
				return nil, fmt.Sprintf("tagrle: bad run at offset %d", i)
			}
			v, _ := strconv.ParseUint(m[2], 16, 8)
			out = append(out, bytes.Repeat([]byte{byte(v)}, n)...)
			i += len(m[0])
		case c >= 0x21 && c <= 0x7E:
			out = append(out, c)
			i++
		default:
			return nil, fmt.Sprintf("tagrle: bad literal at offset %d", i)
		}
	}
	return out, ""
}

func checkDecode(t *testing.T, s string) {
	t.Helper()
	want, wantErr := oracleDecode(s)
	got, err := tagrle.Decode(s)
	gotErr := ""
	if err != nil {
		gotErr = err.Error()
	}
	if gotErr != wantErr {
		t.Errorf("Decode(%q) err=%q want %q", s, gotErr, wantErr)
	}
	if err != nil && got != nil {
		t.Errorf("Decode(%q) non-nil slice with error", s)
	}
	if err == nil && !bytes.Equal(got, want) {
		t.Errorf("Decode(%q) output differs from oracle", s)
	}
	refOut, refE := ref.Decode(s)
	refErr := ""
	if refE != nil {
		refErr = refE.Error()
	}
	if gotErr != refErr || !bytes.Equal(got, refOut) {
		t.Errorf("Decode(%q) differs from reference: err=%q ref=%q", s, gotErr, refErr)
	}
}

// Every byte value at every run length near a boundary, encoded and round-tripped.
func TestEncodeAllBytesBoundaryLengths(t *testing.T) {
	var lengths []int
	for _, r := range [][2]int{{1, 12}, {995, 1010}, {1994, 2006}, {2993, 3005}} {
		for n := r[0]; n <= r[1]; n++ {
			lengths = append(lengths, n)
		}
	}
	for b := 0; b < 256; b++ {
		for _, n := range lengths {
			in := bytes.Repeat([]byte{byte(b)}, n)
			got := tagrle.Encode(in)
			if got != oracleEncode(in) {
				t.Fatalf("Encode(%d x %#x)=%q want %q", n, b, got, oracleEncode(in))
			}
			dec, err := tagrle.Decode(got)
			if err != nil || !bytes.Equal(dec, in) {
				t.Fatalf("round trip %d x %#x: %v", n, b, err)
			}
		}
	}
}

// Every 1 and 2 byte string, and every 3 byte string over a small alphabet.
func TestDecodeShortStringsExhaustive(t *testing.T) {
	for a := 0; a < 256; a++ {
		checkDecode(t, string([]byte{byte(a)}))
		for b := 0; b < 256; b++ {
			checkDecode(t, string([]byte{byte(a), byte(b)}))
		}
	}
	alpha := "~%:04159aAfFgG \x7f\x80"
	var rec func(prefix string, depth int)
	rec = func(prefix string, depth int) {
		checkDecode(t, prefix)
		if depth == 0 {
			return
		}
		for i := 0; i < len(alpha); i++ {
			rec(prefix+string(alpha[i]), depth-1)
		}
	}
	rec("", 5)
}

// Every count from 0 to 1200 with leading zeros and trailing variants.
func TestDecodeRunCounts(t *testing.T) {
	for n := 0; n <= 1200; n++ {
		for _, f := range []string{"~%d:41", "~0%d:41", "~%d:4", "~%d:", "~%d", "~%d-41", "~%d:4g", "x~%d:7ey", "~%d:41~", "~%d:41%%"} {
			checkDecode(t, fmt.Sprintf(f, n))
		}
	}
	checkDecode(t, "~"+strings.Repeat("9", 1<<20)+":41")
	checkDecode(t, "~99999999999999999999999999:41")
}

func TestDecodeRandomDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	alpha := []byte("~~~%%%::00149aAfFgGzZ \n\x7f\x80\xff")
	for iter := 0; iter < 500000; iter++ {
		b := make([]byte, rng.Intn(16))
		for i := range b {
			b[i] = alpha[rng.Intn(len(alpha))]
		}
		checkDecode(t, string(b))
		if t.Failed() {
			t.FailNow()
		}
	}
}

func TestEncodeRandomDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for iter := 0; iter < 20000; iter++ {
		var buf []byte
		for s := rng.Intn(12); s > 0; s-- {
			n := 1 + rng.Intn(8)
			if rng.Intn(20) == 0 {
				n = 990 + rng.Intn(20)
			}
			buf = append(buf, bytes.Repeat([]byte{byte(rng.Intn(256))}, n)...)
		}
		got := tagrle.Encode(buf)
		if got != oracleEncode(buf) || got != ref.Encode(buf) {
			t.Fatalf("Encode differs on %d bytes", len(buf))
		}
	}
}

func TestEncodeNilEmptyAndDecodeEmptyNonNil(t *testing.T) {
	if tagrle.Encode([]byte{}) != "" {
		t.Error("Encode(empty)")
	}
	got, err := tagrle.Decode("")
	if err != nil || got == nil || len(got) != 0 {
		t.Errorf("Decode(\"\")=%v,%v (nil=%v)", got, err, got == nil)
	}
}

// Timing and expansion figures. They log values and do not assert.
func TestLargeInputFigures(t *testing.T) {
	bomb := strings.Repeat("~999:41", 1_000_000) // 7 MB encoded, 999 MB decoded
	start := time.Now()
	out, err := tagrle.Decode(bomb)
	t.Logf("bomb: in=%d out=%d err=%v in %v", len(bomb), len(out), err, time.Since(start))
	out = nil

	rng := rand.New(rand.NewSource(1))
	data := make([]byte, 50<<20)
	rng.Read(data)
	start = time.Now()
	enc := tagrle.Encode(data)
	t.Logf("random 50 MiB: Encode %v, output %d", time.Since(start), len(enc))
	start = time.Now()
	dec, err := tagrle.Decode(enc)
	t.Logf("random 50 MiB: Decode %v, ok=%v err=%v", time.Since(start), bytes.Equal(dec, data), err)

	runs := bytes.Repeat(append(bytes.Repeat([]byte{'a'}, 5), bytes.Repeat([]byte{'b'}, 5)...), 2_000_000)
	start = time.Now()
	s := tagrle.Encode(runs)
	t.Logf("short runs 20 MB: model Encode %v, output %d", time.Since(start), len(s))
	start = time.Now()
	s2 := ref.Encode(runs)
	t.Logf("short runs 20 MB: reference Encode %v, same=%v", time.Since(start), s == s2)
}
