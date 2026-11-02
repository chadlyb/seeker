package agenda_test

import (
	"fmt"
	"math/rand"
	"reflect"
	"slices"
	"testing"

	"scheduler/agenda"
)

type sp = agenda.Span

const base = -3 // lowest minute in the bitmap domain

func bitmap(spans []sp, n int) []bool {
	m := make([]bool, n)
	for _, s := range spans {
		for x := s.Start; x < s.End; x++ {
			if x-base >= 0 && x-base < n {
				m[x-base] = true
			}
		}
	}
	return m
}

func runs(m []bool) []sp {
	var out []sp
	for i := 0; i < len(m); {
		if !m[i] {
			i++
			continue
		}
		j := i
		for j < len(m) && m[j] {
			j++
		}
		out = append(out, sp{Start: i + base, End: j + base})
		i = j
	}
	return out
}

func same(a, b []sp) bool {
	if len(a) == 0 && len(b) == 0 {
		return true
	}
	return reflect.DeepEqual(a, b)
}

func check(t *testing.T, busy []sp, n, ds, de int) {
	t.Helper()
	orig := append([]sp(nil), busy...)
	bm := bitmap(busy, n)
	wantM := runs(bm)
	gotM := agenda.Merge(busy)
	if !same(gotM, wantM) {
		t.Fatalf("Merge(%v)=%v want %v", busy, gotM, wantM)
	}
	if len(gotM) > 0 && len(busy) > 0 && &gotM[0] == &busy[0] {
		t.Fatalf("Merge aliases input")
	}
	if !slices.Equal(orig, busy) {
		t.Fatalf("input mutated: %v -> %v", orig, busy)
	}
	total := 0
	for _, b := range bm {
		if b {
			total++
		}
	}
	if g := agenda.TotalBusy(busy); g != total {
		t.Fatalf("TotalBusy(%v)=%d want %d", busy, g, total)
	}
	fm := make([]bool, n)
	for x := ds; x < de; x++ {
		if x-base >= 0 && x-base < n {
			fm[x-base] = !bm[x-base]
		}
	}
	wantF := runs(fm)
	gotF := agenda.Free(busy, ds, de)
	if !same(gotF, wantF) {
		t.Fatalf("Free(%v,%d,%d)=%v want %v", busy, ds, de, gotF, wantF)
	}
	for _, w := range gotF {
		if w.Len() <= 0 {
			t.Fatalf("empty window in Free(%v,%d,%d)", busy, ds, de)
		}
	}
	if !slices.Equal(orig, busy) {
		t.Fatalf("Free mutated input")
	}
}

// Every list of up to 3 spans over 7 endpoints, against every day inside the domain.
func TestBitmapExhaustive(t *testing.T) {
	const lo, hi, n = 0, 6, 14
	var all []sp
	for a := lo; a <= hi; a++ {
		for b := lo; b <= hi; b++ {
			all = append(all, sp{a, b})
		}
	}
	count := 0
	days := [][2]int{{0, 6}, {1, 5}, {2, 2}, {4, 2}, {-2, 8}, {3, 4}, {0, 1}, {5, 6}, {-3, 0}, {6, 9}}
	for _, a := range all {
		for _, d := range days {
			check(t, []sp{a}, n, d[0], d[1])
			count++
		}
		for _, b := range all {
			for _, d := range days {
				check(t, []sp{a, b}, n, d[0], d[1])
				count++
			}
			for _, c := range all {
				check(t, []sp{a, b, c}, n, 1, 5)
				count++
			}
		}
	}
	t.Logf("checked %d cases", count)
}

func TestBitmapRandom(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	const n = 1500
	for it := 0; it < 200000; it++ {
		k := rng.Intn(15)
		busy := make([]sp, k)
		for i := range busy {
			st := rng.Intn(1440+3) + base
			busy[i] = sp{st, st + rng.Intn(180) - 10}
			if busy[i].End > 1490 {
				busy[i].End = 1490
			}
		}
		ds := rng.Intn(1440)
		de := rng.Intn(1441)
		check(t, busy, n, ds, de)
	}
}

func parseOracle(s string) (sp, bool) {
	if len(s) != 11 || s[2] != ':' || s[5] != '-' || s[8] != ':' {
		return sp{}, false
	}
	for _, i := range []int{0, 1, 3, 4, 6, 7, 9, 10} {
		if s[i] < '0' || s[i] > '9' {
			return sp{}, false
		}
	}
	d := func(i int) int { return int(s[i]-'0')*10 + int(s[i+1]-'0') }
	h1, m1, h2, m2 := d(0), d(3), d(6), d(9)
	if h1 > 23 || m1 > 59 || m2 > 59 || h2 > 24 || (h2 == 24 && m2 != 0) {
		return sp{}, false
	}
	a, b := h1*60+m1, h2*60+m2
	if b <= a {
		return sp{}, false
	}
	return sp{a, b}, true
}

func checkParse(t *testing.T, s string) {
	t.Helper()
	want, ok := parseOracle(s)
	got, err := agenda.ParseSpan(s)
	if ok {
		if err != nil || got != want {
			t.Fatalf("ParseSpan(%q)=%v,%v want %v", s, got, err, want)
		}
		if f := agenda.FormatSpan(got); f != s {
			t.Fatalf("FormatSpan(%v)=%q want %q", got, f, s)
		}
		return
	}
	if err == nil {
		t.Fatalf("ParseSpan(%q)=%v want error", s, got)
	}
	if err.Error() != fmt.Sprintf("agenda: bad span %q", s) {
		t.Fatalf("ParseSpan(%q) message %q", s, err.Error())
	}
	if got != (sp{}) {
		t.Fatalf("ParseSpan(%q) non-zero span %v with error", s, got)
	}
}

func TestParseAllValidClockPairs(t *testing.T) {
	for a := 0; a < 1440; a += 1 {
		for b := 0; b <= 1440; b += 7 {
			checkParse(t, fmt.Sprintf("%02d:%02d-%02d:%02d", a/60, a%60, b/60, b%60))
		}
		checkParse(t, fmt.Sprintf("%02d:%02d-24:00", a/60, a%60))
	}
}

func TestParseHourMinuteGrid(t *testing.T) {
	mins := []int{0, 1, 30, 59, 60, 99}
	for h1 := 0; h1 < 100; h1++ {
		for _, m1 := range mins {
			for h2 := 0; h2 < 100; h2++ {
				for _, m2 := range mins {
					checkParse(t, fmt.Sprintf("%02d:%02d-%02d:%02d", h1, m1, h2, m2))
				}
			}
		}
	}
}

func TestParseByteMutations(t *testing.T) {
	for _, base := range []string{"09:00-10:30", "23:00-24:00", "00:00-00:01"} {
		for p := 0; p < len(base); p++ {
			for v := 0; v < 256; v++ {
				b := []byte(base)
				b[p] = byte(v)
				checkParse(t, string(b))
			}
			checkParse(t, base[:p])
			checkParse(t, base[:p]+base[p+1:])
			checkParse(t, base[:p]+"x"+base[p:])
		}
		checkParse(t, base+" ")
		checkParse(t, "٠٩:00-10:30")
	}
}

func TestReportedSymptoms(t *testing.T) {
	s := func(x string) sp {
		v, err := agenda.ParseSpan(x)
		if err != nil {
			t.Errorf("ParseSpan(%q): %v", x, err)
		}
		return v
	}
	fm := func(l []sp) []string {
		out := []string{}
		for _, v := range l {
			out = append(out, agenda.FormatSpan(v))
		}
		return out
	}
	busy := []sp{s("10:00-12:00"), s("10:30-11:00"), s("11:45-13:00")}
	day := s("09:00-17:00")
	t.Logf("symptom 1 Merge: %v", fm(agenda.Merge(busy)))
	t.Logf("symptom 1 Free:  %v", fm(agenda.Free(busy, day.Start, day.End)))
	t.Logf("symptom 2 Free:  %v", fm(agenda.Free([]sp{s("09:00-09:30")}, day.Start, day.End)))
	v, err := agenda.ParseSpan("23:00-24:00")
	t.Logf("symptom 3 Parse: %v %v", v, err)
}
