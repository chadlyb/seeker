# Bug report: wrong free windows in the `agenda` package

The Go module at `/app` (module path `scheduler`, Go 1.25, standard library
only) contains the package `scheduler/agenda` in `/app/agenda`. It computes free
windows of a day from a list of busy spans and parses/formats `HH:MM-HH:MM`
strings. The package has a small test suite that passes, but users report the
following problems. Find and fix the underlying bugs.

## Reported symptoms

1. **Busy time disappears.** A user had the meetings `10:00-12:00`,
   `10:30-11:00` and `11:45-13:00` and asked for free windows in a 09:00-17:00
   day. The result claimed `11:00-11:45` was free, although it is inside the
   first meeting. Any input where a span is fully contained in the previous one
   and a later span overlaps the end of that previous one seems to be affected,
   both in `Merge` and in `Free`.
2. **Phantom empty window.** When the first meeting starts exactly at the start
   of the day (e.g. busy `09:00-09:30`, day `09:00-17:00`), `Free` returns a
   zero-length window `09:00-09:00` in front of the real result. The contract
   says windows are never empty.
3. **Midnight rejected.** `ParseSpan("23:00-24:00")` returns an error even
   though the documentation says the end of a span may be `24:00`.

## Contract (what the fixed package must do)

Do not change exported names or signatures. The documented behaviour is:

```go
package agenda

// Span is a half-open interval [Start, End) in minutes since midnight.
type Span struct{ Start, End int }

// Len returns End - Start.
func (s Span) Len() int

// Merge returns the input coalesced: spans with End <= Start are dropped, the
// rest are sorted by Start, and spans that overlap or touch (one's End equals
// the next one's Start) are combined into one. The result is sorted, the spans
// in it are pairwise disjoint and non-touching, and the input slice is not
// modified. An empty input yields an empty result.
func Merge(spans []Span) []Span

// Free returns the windows inside [dayStart, dayEnd) not covered by busy, in
// increasing order. Windows are never empty (Len() > 0). Busy time outside the
// day is ignored (a busy span may start before dayStart or end after dayEnd).
// If dayEnd <= dayStart the result is empty. With no busy time the result is
// the single window [dayStart, dayEnd).
func Free(busy []Span, dayStart, dayEnd int) []Span

// TotalBusy returns the sum of Len() over Merge(spans).
func TotalBusy(spans []Span) int

// ParseSpan parses "HH:MM-HH:MM" (exactly 11 characters, two digits each).
// The start must be between 00:00 and 23:59. The end must be between 00:00 and
// 23:59, or exactly 24:00. The end must be strictly after the start. Any other
// input returns the error fmt.Errorf("agenda: bad span %q", s).
func ParseSpan(s string) (Span, error)

// FormatSpan is the inverse of ParseSpan: "%02d:%02d-%02d:%02d" with hours and
// minutes of Start and End (so 1440 formats as 24:00).
func FormatSpan(s Span) string
```

Empty results may be returned as nil or as an empty slice. Any `_test.go` files
you add or change are removed before verification; the verifier uses its own
tests, which import `scheduler/agenda`.
