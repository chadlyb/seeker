# dagrun: a concurrent executor for dependency graphs

Implement a package that runs a set of named tasks with dependencies, respecting
a parallelism limit, with precise and deterministic scheduling, failure and
cancellation semantics.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `dagrun`, Go 1.25).
  Standard library only; do not change the module path.
- Put your code in package `dagrun` in the module root.
- Any `_test.go` files you write are removed before verification. The verifier's
  tests import `dagrun` and run with `go test -race`; they drive tasks with
  channels ("gates") so that scheduling decisions are observable and
  deterministic, and use multi-second timeouts only to detect hangs.

## API (exactly)

```go
package dagrun

type Status int

const (
	Succeeded Status = iota + 1 // Run returned nil
	Failed                      // Run returned an error or panicked
	Skipped                     // never started because a dependency failed or was skipped
	Canceled                    // never started for any other reason (ctx done, fail-fast)
)

// String returns "succeeded", "failed", "skipped" or "canceled"
// ("unknown" for any other value).
func (s Status) String() string

type Task struct {
	Name string
	Deps []string // names of tasks that must succeed before this one starts
	Run  func(ctx context.Context) error
}

type Options struct {
	Parallelism int  // maximum number of tasks running at once; <= 0 means no limit
	FailFast    bool // stop starting new tasks after the first failure
}

type Report struct {
	Status map[string]Status // every task name -> final status
	Errors map[string]error  // the error of every Failed task (and nothing else)
	Order  []string          // task names in the order they were started
}

var (
	ErrInvalid    = errors.New("dagrun: invalid task graph")
	ErrCycle      = errors.New("dagrun: cycle")
	ErrTaskFailed = errors.New("dagrun: task failed")
)

func Execute(ctx context.Context, tasks []Task, opts Options) (*Report, error)
```

## Validation (before anything runs)

Checked in this order; the first problem is returned as `(nil, err)`:

1. For each task in slice order: an empty `Name` ->
   `fmt.Errorf("%w: empty task name", ErrInvalid)`; a name seen before ->
   `fmt.Errorf("%w: duplicate task %q", ErrInvalid, name)`; a nil `Run` ->
   `fmt.Errorf("%w: task %q has nil Run", ErrInvalid, name)`.
2. For each task in slice order, for each dependency in order: a name that is
   not a task -> `fmt.Errorf("%w: task %q depends on unknown task %q", ErrInvalid, name, dep)`.
3. A dependency cycle -> an error wrapping `ErrCycle` whose message is
   `dagrun: cycle: ` followed by the names of the tasks on one cycle, joined by
   ` -> `, starting and ending with the same task (e.g. `dagrun: cycle: a -> b -> a`,
   or `dagrun: cycle: a -> a` for a task that depends on itself). Which cycle and
   which start task are reported is up to you.

Duplicate names inside one task's `Deps` are allowed and treated as a single
dependency. An empty task list is valid: the report has empty (non-nil) maps and
an empty `Order`, and the error is nil.

## Scheduling

- A task is **ready** when all its dependencies have `Succeeded`. Initially the
  tasks without dependencies are ready.
- Whenever fewer than `Parallelism` tasks are running (no limit if
  `Parallelism <= 0`), at least one task is ready, and the executor has not
  **stopped** (see below), it starts the ready task with the **lexicographically
  smallest name** (byte-wise string comparison). Starting a task appends its
  name to `Order` and calls its `Run` in its own goroutine. Starting must be
  prompt: as soon as a task finishes, the next ready task (if any) is started
  without waiting for anything else.
- `Run` receives a context derived from `ctx`. It is canceled when `ctx` is
  done, when a failure occurs with `FailFast` set, and when `Execute` returns.
- A task whose `Run` returns nil is `Succeeded`. A task whose `Run` returns an
  error is `Failed` and the error is stored in `Errors`. A panic inside `Run` is
  recovered and treated as a failure with the error
  `fmt.Errorf("dagrun: task %q panicked: %v", name, recovered)`.
- The executor **stops** (starts no more tasks) when `ctx` is done, or when any
  task fails and `FailFast` is set. Tasks already running continue until they
  return; `Execute` always waits for all started tasks before returning. Before
  each start the executor must check `ctx.Err()` and stop instead of starting
  if it is non-nil.
- Without `FailFast`, a failure only prevents the (transitive) dependents of the
  failed task from running; unrelated tasks keep running.
- When nothing is running and nothing more can be started, every task that was
  never started gets its final status: `Skipped` if at least one of its
  dependencies is `Failed` or `Skipped` (this propagates transitively through
  chains of dependencies), otherwise `Canceled`.
- `Status` contains every task. `Errors` contains exactly the `Failed` tasks.
  `Order` contains exactly the started tasks in start order.

## Return value

`Execute` returns the report (never nil after successful validation) together
with:

- an error wrapping `ErrTaskFailed` if any task is `Failed`;
- otherwise `ctx.Err()` if any task is `Canceled`;
- otherwise nil (all tasks `Succeeded`).

## Example

Tasks `a` (deps `c`), `b`, `c`, `d` (deps `a`, `b`), `e` (deps `d`), `f`, all
succeeding, with `Parallelism: 1`: ready set is `{b, c, f}`, so `b` starts,
then `c`; `a` becomes ready, `{a, f}` -> `a`; then `{d, f}` -> `d`; `{e, f}` ->
`e`; finally `f`. `Order` is `[b c a d e f]`.
