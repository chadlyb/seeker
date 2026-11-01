// Break tests for agenda-bugfix. The oracles derive from the contract in
// instruction.md: a minute bitmap for Merge/Free/TotalBusy, and a spec-written
// validator for ParseSpan.
package agenda_test

import (
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"slices"
	"testing"

	"scheduler/agenda"
)

type S = agenda.Span

const lo, hi = -60, 1560

func bitmap(spans []S) []bool {
	m := make([]bool, hi-lo)
	for _, s := range spans {
		for x := s.Start; x < s.End; x++ {
			m[x-lo] = true
		}
	}
	return m
}

func randSpans(rng *rand.Rand) []S {
	out := make([]S, rng.Intn(10))
	for i := range out {
		a := lo + rng.Intn(hi-lo)
		b := a + rng.Intn(120) - 20
		if rng.Intn(4) == 0 { // force long containers
			b = a + rng.Intn(400)
		}
		if b > hi {
			b = hi
		}
		if b < lo {
			b = lo
		}
		out[i] = S{a, b}
	}
	return out
}

func TestMergeFreeAgainstBitmap(t *testing.T) {
	rng := rand.New(rand.NewSource(2025))
	for iter := 0; iter < 200000; iter++ {
		in := randSpans(rng)
		orig := append([]S(nil), in...)
		merged := agenda.Merge(in)
		if !slices.Equal(in, orig) {
			t.Fatalf("Merge modified input %v -> %v", orig, in)
		}
		for i, s := range merged {
			if s.Len() <= 0 || (i > 0 && s.Start <= merged[i-1].End) {
				t.Fatalf("Merge(%v)=%v violates shape", in, merged)
			}
		}
		busy := bitmap(in)
		if !reflect.DeepEqual(bitmap(merged), busy) {
			t.Fatalf("Merge(%v)=%v changes coverage", in, merged)
		}
		count := 0
		for _, b := range busy {
			if b {
				count++
			}
		}
		if got := agenda.TotalBusy(in); got != count {
			t.Fatalf("TotalBusy(%v)=%d want %d", in, got, count)
		}

		ds := lo + rng.Intn(hi-lo)
		de := lo + rng.Intn(hi-lo)
		free := agenda.Free(in, ds, de)
		if de <= ds && len(free) != 0 {
			t.Fatalf("Free(%v,%d,%d)=%v want empty", in, ds, de, free)
		}
		fm := bitmap(free)
		for x := lo; x < hi; x++ {
			want := x >= ds && x < de && !busy[x-lo]
			if fm[x-lo] != want {
				t.Fatalf("Free(%v,%d,%d)=%v wrong at minute %d", in, ds, de, free, x)
			}
		}
		for i, w := range free {
			if w.Len() <= 0 || (i > 0 && w.Start <= free[i-1].End) {
				t.Fatalf("Free(%v,%d,%d)=%v not maximal/sorted/non-empty", in, ds, de, free)
			}
		}
	}
}

func TestExtremeValuesDoNotPanic(t *testing.T) {
	spans := []S{{math.MinInt, math.MaxInt}, {math.MaxInt - 1, math.MaxInt}, {0, 0}, {5, math.MinInt}}
	t.Logf("Merge=%v", agenda.Merge(spans))
	t.Logf("Free=%v", agenda.Free(spans, 0, 1440))
	t.Logf("Free(nil,MinInt,MaxInt)=%v", agenda.Free(nil, math.MinInt, math.MaxInt))
	if got := agenda.Merge(nil); len(got) != 0 {
		t.Errorf("Merge(nil)=%v", got)
	}
	if got := agenda.Merge([]S{}); len(got) != 0 {
		t.Errorf("Merge(empty)=%v", got)
	}
	big := make([]S, 2_000_000)
	for i := range big {
		big[i] = S{i * 2, i*2 + 1}
	}
	if n := len(agenda.Merge(big)); n != len(big) {
		t.Errorf("large Merge len=%d", n)
	}
}

func TestParseSpanGrid(t *testing.T) {
	mins := []int{0, 1, 30, 59, 60, 61, 99}
	checked := 0
	for sh := 0; sh < 100; sh++ {
		for _, sm := range mins {
			for eh := 0; eh < 100; eh++ {
				for _, em := range mins {
					in := fmt.Sprintf("%02d:%02d-%02d:%02d", sh, sm, eh, em)
					start, end := sh*60+sm, eh*60+em
					validStart := sh <= 23 && sm <= 59
					validEnd := (eh <= 23 && em <= 59) || (eh == 24 && em == 0)
					ok := validStart && validEnd && end > start
					got, err := agenda.ParseSpan(in)
					checked++
					if ok {
						if err != nil || got != (S{start, end}) {
							t.Fatalf("ParseSpan(%q)=%v,%v", in, got, err)
						}
						if f := agenda.FormatSpan(got); f != in {
							t.Fatalf("FormatSpan(%v)=%q want %q", got, f, in)
						}
					} else {
						want := fmt.Sprintf("agenda: bad span %q", in)
						if err == nil || err.Error() != want || got != (S{}) {
							t.Fatalf("ParseSpan(%q)=%v,%v want %q", in, got, err, want)
						}
					}
				}
			}
		}
	}
	t.Logf("checked %d strings", checked)
}

func TestParseSpanMalformedShapes(t *testing.T) {
	for _, in := range []string{
		"", "-", "24:00-24:00", "24:00-00:00", "23:59-24:01", "23:00-24:60",
		"23:00-24:00\n", " 23:00-24:0", "23:00-2٤:00", "٠٩:00-10:00",
		"09:00–10:00", "09:00-1\x00:00", "09:00+10:00", "09-00-10-00", "0900-1000xx",
	} {
		if got, err := agenda.ParseSpan(in); err == nil {
			t.Errorf("ParseSpan(%q)=%v, want error", in, got)
		} else if want := fmt.Sprintf("agenda: bad span %q", in); err.Error() != want {
			t.Errorf("ParseSpan(%q) err=%q want %q", in, err, want)
		}
	}
}
