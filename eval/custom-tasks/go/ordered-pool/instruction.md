# opool: an order-preserving bounded worker pool

Implement a generic worker pool that processes a stream of items concurrently
but delivers the results in the original order.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `opool`, Go 1.25).
  Standard library only; do not change the module path.
- Put your code in package `opool` in the module root.
- Any `_test.go` files you write are removed before verification. The verifier's
  tests import the package as `opool` and run with `go test -race`; any data
  race reported by the race detector fails the task.

Exported API (exactly):

```go
package opool

// Result is the outcome for one input item.
type Result[R any] struct {
	Index int   // 0-based position of the item in the input stream
	Value R     // fn's first return value (zero value for skipped or panicked items)
	Err   error // fn's error, ErrPanic-wrapped error, or ctx.Err()
}

// ErrPanic marks a Result whose fn call panicked.
var ErrPanic = errors.New("opool: worker panicked")

// Run starts the pool and returns the result stream.
func Run[T, R any](
	ctx context.Context,
	workers int,
	inputs <-chan T,
	fn func(ctx context.Context, index int, item T) (R, error),
) <-chan Result[R]
```

## Contract

1. `Run` returns immediately; all work happens in goroutines it starts.
   `workers < 1` is treated as `1`.
2. Items are read from `inputs` in order and numbered 0, 1, 2, ... (`Index`).
   Every item the pool reads leads to exactly one `Result` on the returned
   channel.
3. **Ordering:** results are delivered in increasing `Index` order (0, then 1,
   then 2, ...) regardless of the order in which the `fn` calls finish.
4. **Bounded concurrency:** at most `workers` calls of `fn` are in progress at
   any time. Calls are started in index order: the call for item `i+1` starts
   no earlier than the call for item `i` (a free worker always takes the
   lowest-numbered item not yet started).
5. **Bounded read-ahead, but no idle workers:** the pool must not read
   unboundedly far ahead of the consumer. At any time, the number of items read
   from `inputs` whose result has not yet been delivered ("pending items") must
   be at most `4*workers + 4`. (Reading items one at a time as workers become
   free, with small channel buffers, satisfies this; reading the whole input
   into a slice or starting a goroutine per item does not.)
   Conversely, a free worker must not sit idle only because an earlier item's
   result is still pending: whenever fewer than `workers` calls are in progress
   and fewer than `2*workers` items are pending, the pool must read the next
   item (if one is available) and start its call. Example with 3 workers: items
   0, 3 running and 1, 2 finished but undelivered (because 0 is still running)
   means 4 pending and 2 in progress, so item 4 must be read and started.
6. `fn` receives `ctx` (or a context derived from it that is done when `ctx`
   is done), the item's index and the item.
7. **Panics:** if `fn` panics, the panic is recovered. The item's `Result` has
   `Err = fmt.Errorf("%w: %v", ErrPanic, recovered)` -- so
   `errors.Is(err, ErrPanic)` is true and the message contains the panic value
   formatted with `%v` -- and the zero `Value`. The pool keeps running.
8. **Completion:** when `inputs` is closed and the results of all items read
   have been delivered, the output channel is closed.
9. **Cancellation:** when `ctx` is done, the pool stops reading from `inputs`
   (it must not read another item after observing that `ctx` is done).
   Items already read whose `fn` call has not started are not processed: the
   pool must check `ctx.Err()` immediately before each `fn` call and, if it is
   non-nil, skip the call and deliver `Result{Index: i, Err: ctx.Err()}` with the
   zero `Value`. Calls already in progress run to completion and their results
   are delivered normally. The output channel is then closed. Ordering (rule 3)
   still holds for everything delivered.
10. **No leaks:** once the output channel is closed, every goroutine started by
    `Run` exits promptly (within a fraction of a second) without needing any
    further action from the caller.
11. A slow consumer may block the pool (back-pressure is expected); the pool
    must never deadlock as long as the consumer keeps reading, and the
    consumer must be able to read all results by ranging over the channel.
12. If `inputs` is closed and empty, the output channel is closed with no
    results.

The tests drive `fn` with explicit gates (channels) to make scheduling
deterministic, and check ordering, maximum concurrency, read-ahead, panic
recovery, cancellation behaviour and goroutine cleanup.
