package agenda_test

import (
	"reflect"
	"testing"

	"scheduler/agenda"
)

func TestMergeDisjoint(t *testing.T) {
	got := agenda.Merge([]agenda.Span{{600, 660}, {120, 180}, {700, 720}})
	want := []agenda.Span{{120, 180}, {600, 660}, {700, 720}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestMergeTouching(t *testing.T) {
	got := agenda.Merge([]agenda.Span{{60, 120}, {120, 180}})
	want := []agenda.Span{{60, 180}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestFreeMiddle(t *testing.T) {
	got := agenda.Free([]agenda.Span{{600, 660}}, 540, 1020)
	want := []agenda.Span{{540, 600}, {660, 1020}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestParseFormatRoundTrip(t *testing.T) {
	s, err := agenda.ParseSpan("09:00-10:30")
	if err != nil {
		t.Fatal(err)
	}
	if s != (agenda.Span{540, 630}) {
		t.Fatalf("got %v", s)
	}
	if f := agenda.FormatSpan(s); f != "09:00-10:30" {
		t.Fatalf("FormatSpan = %q", f)
	}
}

func TestParseRejectsReversed(t *testing.T) {
	if _, err := agenda.ParseSpan("10:00-09:00"); err == nil {
		t.Fatal("expected error")
	}
}
