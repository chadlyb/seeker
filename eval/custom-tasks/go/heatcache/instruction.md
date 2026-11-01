# heatcache: a bounded cache with heat, pins and decay

Implement a bounded in-memory cache whose eviction policy is defined below.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `heatcache`, Go 1.25).
  Standard library only (`container/heap` is fine); do not change the module path.
- Put your code in package `heatcache` in the module root.
- Any `_test.go` files you write are removed before verification; the verifier's
  tests import the package as `heatcache`.

Exported API (exactly):

```go
package heatcache

var ErrAllPinned = errors.New("heatcache: all entries pinned")

type Cache struct { /* ... */ }

// New returns an empty cache holding at most capacity entries. It panics if
// capacity < 1.
func New(capacity int) *Cache

func (c *Cache) Put(key string, value int) (evicted string, err error)
func (c *Cache) Get(key string) (value int, ok bool)
func (c *Cache) Heat(key string) (heat int, ok bool)
func (c *Cache) Pin(key string) bool
func (c *Cache) Unpin(key string) bool
func (c *Cache) Decay()
func (c *Cache) Len() int
func (c *Cache) Hottest(n int) []string
```

The cache does not need to be safe for concurrent use.

## Semantics

Every entry has a `value`, a `heat` (int, always >= 1), a `seq` (insertion
sequence number) and a `pinned` flag. The cache keeps a counter that starts at
0 and is incremented every time a **new key** is inserted; the new entry's `seq`
is the counter value after incrementing. Re-inserting a key that was evicted or
never present counts as a new key and gets a fresh `seq`.

- `Get(key)`: on a hit, increment the entry's heat by 1 and return
  `(value, true)`. On a miss return `(0, false)` and change nothing.
- `Put(key, value)`:
  - If `key` is present: replace its value, increment its heat by 1, keep its
    `seq` and pin state. Return `("", nil)`.
  - Otherwise, if `Len() < capacity`: insert with heat 1 and a new `seq`.
    Return `("", nil)`.
  - Otherwise the cache is full. Choose the **victim** among the unpinned
    entries: the entry with the smallest heat; ties are broken by the smallest
    `seq` (the earliest inserted). If there is no unpinned entry, return
    `("", ErrAllPinned)` and leave the cache unchanged (the new key is not
    inserted). Otherwise remove the victim, insert the new entry (heat 1, new
    `seq`) and return `(victimKey, nil)`.
- `Heat(key)`: returns `(heat, true)` for a present key without changing
  anything, `(0, false)` otherwise.
- `Pin(key)` / `Unpin(key)`: set or clear the pinned flag. Return `true` if the
  key is present (even if the flag was already in that state), `false` if it is
  absent. Pinned entries still gain heat normally; they are simply never chosen
  as victims.
- `Decay()`: for every entry, `heat = max(1, heat / 2)` using integer division.
  `seq` values and pins are unchanged.
- `Len()`: number of entries.
- `Hottest(n)`: the keys of up to `n` entries with the highest heat, ordered by
  heat descending and, for equal heat, by key ascending (byte-wise string
  comparison). For `n <= 0` or an empty cache it returns an empty (possibly nil)
  slice. It does not change any state.

## Performance

The verifier runs a workload with capacity 10,000 consisting of 1,000,000
mixed `Put`/`Get` calls over 20,000 distinct keys plus a `Decay()` every 10,000
operations, and requires it to finish in well under 20 seconds with the race
detector enabled. `Put`, `Get`, `Pin`, `Unpin` and `Heat` must therefore run in
O(log n) (or better) time; a linear scan to find the victim on every eviction
is far too slow. `Decay()` and `Hottest(n)` may take O(n) or O(n log n) time.

## Example

```go
c := New(2)
c.Put("a", 1)          // seq 1
c.Put("b", 2)          // seq 2
c.Get("a")             // a: heat 2
ev, _ := c.Put("c", 3) // full: victims a(heat 2), b(heat 1) -> evicts "b"; ev == "b"
ev, _ = c.Put("d", 4)  // a(2), c(1) -> evicts "c"
c.Pin("a")
c.Pin("d")
_, err := c.Put("e", 5) // err == ErrAllPinned, Len() still 2
```
