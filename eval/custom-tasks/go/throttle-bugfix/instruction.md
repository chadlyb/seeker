# Bug report: the `throttle` limiter misbehaves under load and on shutdown

The Go module at `/app` (module path `throttle`, Go 1.25, standard library only)
contains the package `throttle/throttle` in `/app/throttle`: a per-key token
bucket limiter that is refilled by explicit `Tick()` calls (or by `Run`, which
ticks on a timer). Its own tests pass, but these problems were reported. Find
and fix the bugs; keep the exported API unchanged.

## Reported symptoms

1. **Data race / negative tokens.** Running our integration suite with
   `go test -race` reports a data race between `Allow` and `Tick` on a bucket's
   token count. In production, with many goroutines calling `Allow` for the same
   key, `Tokens(key)` has been observed to return `-1`.
2. **One token too many.** With `burst = 3`, after draining a key with three
   `Allow` calls and then calling `Tick()` ten times, `Allow(key)` succeeds
   **four** times before it starts returning false. It should succeed three
   times; the burst is the hard cap.
3. **Shutdown hangs.** Goroutines blocked in `Wait` never return after
   `Close()` is called. They should return `ErrClosed` promptly.
4. **Too many waiters released.** With `burst = 1`, a drained key and five
   goroutines blocked in `Wait` on that key, a single `Tick()` lets more than
   one of them return `nil`, and `Tokens(key)` afterwards reports a negative
   number. Exactly one waiter should get the single token; the others must keep
   waiting.

## Contract (what the fixed package must do)

```go
package throttle

var ErrClosed = errors.New("throttle: limiter closed")

// New returns a limiter whose buckets hold at most burst tokens.
// It panics if burst < 1.
func New(burst int) *Limiter

// Allow takes one token from key's bucket and returns true, or returns false
// if the bucket is empty or the limiter is closed. A key that has never been
// used has a full bucket (burst tokens).
func (l *Limiter) Allow(key string) bool

// Wait takes a token from key's bucket, blocking until one is available.
// Procedure: if the limiter is closed, return ErrClosed. Otherwise, if a token
// is available, take it and return nil. Otherwise block until a token is added
// (then retry the procedure from the start), ctx is done (return ctx.Err()),
// or the limiter is closed (return ErrClosed). A Wait that returns an error
// never consumes a token. When several waiters are blocked and one token is
// added, exactly one of them takes it; token counts never become negative.
func (l *Limiter) Wait(ctx context.Context, key string) error

// Tick adds one token to every existing bucket that is below burst (never
// above burst) and wakes blocked waiters. Tick on a closed limiter does nothing.
func (l *Limiter) Tick()

// Tokens reports the number of tokens currently in key's bucket; burst for a
// key that has never been used. Works after Close too.
func (l *Limiter) Tokens(key string) int

// Close marks the limiter closed and wakes all blocked waiters (they return
// ErrClosed). Later Allow calls return false and Wait returns ErrClosed
// immediately. Close is idempotent.
func (l *Limiter) Close()

// Run calls Tick every interval until ctx is done or the limiter is closed,
// then returns.
func (l *Limiter) Run(ctx context.Context, interval time.Duration)
```

All methods must be safe for concurrent use. The verifier runs its tests with
`go test -race`; any data race report fails the task. The tests drive `Tick()`
directly so that token accounting is deterministic, and use timeouts of several
seconds only to detect hangs. Any `_test.go` files you add or change are removed
before verification; the verifier's tests import `throttle/throttle`.
