# dagrun review: custom-deepseek-fp4-r1

Reviewed file: `review/code/dagrun/dagrun.go` (347 lines). Line citations refer to it.
Break tests: `break_test.go`, beside this file.

## Verdict

**Score 3 of 5. Verdict: changes.**

The behavior is correct. I found no spec violation in any test I could construct.
The score comes from structure and scaling, not from correctness:

- `Execute` is one 222-line function with vestigial control flow.
- No exported identifier has a doc comment.
- The scheduler and the skip pass are quadratic.

The fixes are small and need no redesign. This is the high end of a 3.

## Test setup

All runs used the prebuilt image, with no network, on a copy of the code:

```
docker run --rm --network none -v ~/eval/review-go/code/dagrun:/src:ro -v $PWD:/s:ro \
  custom-go/dagrun:run bash -c 'cp -r /src/. /app/ && cd /app && ...'
```

`go version` reported go1.27.3 linux/amd64. `go.mod` was left as supplied.
The VM source folder stayed unchanged. No containers remain.

## How far to trust the break tests

- `TestModelGated` compares the code with a separate sequential model of the spec.
  It gates each task and releases one at a time. It checks each start set, then
  the final `Order`, `Status`, `Errors` and the return value. Graphs, limits,
  fail-fast and cancel points are random, and the seed is logged.
- `TestStressInvariants` runs ungated random graphs and checks invariants. It also
  checks that the goroutine count returns to its baseline.
- The reference passes the model and stress tests, so those tests do not encode
  this code's quirks. The reference fails one `Edge` test, covered under "What is good".
- Three mutants of this code all failed `TestModelGated` (run):
  - reversed name comparison at line 211
  - a slot leak on the panic path (`running++` at line 152)
  - no `ctx.Err()` check at line 203

The model test settles for 3 ms after each release, because a completion that
starts nothing has no observable signal. This is the only sleep used for ordering.
It produced no flakes in the runs below.

## Correctness

### Passes (run)

```
gofmt -l .     -> no output
go vet ./...   -> no output
cp hidden test; go test -race -count=20 -timeout 500s .
ok  	dagrun	31.962s
go test -race -run "Model|Stress|Edge" -count=30 -cpu 1,2,12 -timeout 400s .
ok  	dagrun	64.501s
```

The `Edge` tests confirmed these behaviors:

- Exact validation messages and their order. Validation wins over a canceled ctx.
- Cycle paths are real, closed and simple over 500 random graphs. A tail into a
  cycle stays out of the message.
- All-succeeded returns nil even when ctx is canceled during the last task.
- An empty list with a canceled ctx returns nil.
- `DeadlineExceeded` passes through. `Failed` outranks `Canceled`.
- Skips propagate against slice order and through mixed Canceled/Skipped deps.
- `ctx.Err()` is checked before each start, even inside a burst of starts.
  A custom context that flips on its Nth `Err` call proved this.
- Panics with a string, an error, an int and nil are all failures. A panic frees its slot.
- The input is not mutated. Concurrent and nested `Execute` calls are race-free.

No race, deadlock, lost wakeup or goroutine leak appeared with spec-conforming tasks.

### Findings

**F1. `Run` calling `runtime.Goexit` hangs `Execute` forever (run). Low.**
`t.Fatal` and `t.FailNow` call `Goexit`. Line 150 sees a nil `recover()` and does
nothing, so `completeTask` never runs and `running` stays above zero. The spec does
not cover this case, and the reference hangs the same way. A `finished` flag in the
deferred function would fix it.

```
go test -race -run Probe -count=1 -timeout 60s .
--- FAIL: TestProbeGoexitInRun (3.00s)
    Execute hung for 3s after Run called runtime.Goexit
```

**F2. The panic value is formatted while holding the scheduler lock (run). Low.**
Line 151 takes `mu`, then line 152 evaluates `fmt.Errorf`. That call runs user
`String` or `Error` code. A slow method blocks every completion and start. The
trigger is unusual, but the spec does demand prompt starts. The reference formats
outside its scheduler and passes. The fix is to format before `mu.Lock()`.

```
--- FAIL: TestProbePanicValueFormattedUnderLock (2.00s)
    c did not start in 2s: a's panic value String holds up the scheduler
```

**Observation, not a defect: FailFast has no effect within a start burst (run).**
With no limit, line 217 loops under `mu`, so no completion can register until every
ready task has started. With 20000 ready tasks, all 20000 started even though the
first failed at once. The reference also started 20000. The spec does not define
when the executor learns of a failure.

## Robustness on large graphs

**F3. Scheduling is O(n^2) (run). Medium.** Each start or wake rescans all tasks
(lines 209-215) while holding `mu`. A sorted ready heap would give O(n log n).

**F4. Skip propagation is O(n^2) at worst (run). Low.** Lines 246-260 sweep the slice
until nothing changes. A chain listed against dependency order moves one link per pass.
The numbers below mix this with F3.

**F5. The cycle message is built with `+=` (run). Low to medium.** Lines 95-101 are
quadratic in cycle length. `strings.Join` fixes this in one line. It only matters
for very long cycles.

`PERF=1 go test -run Perf -v -timeout 150s .`, without `-race`, seconds:

| Case | n | This code | Reference |
|---|---|---|---|
| wide, p=8 | 5,000 | 0.039 | 0.005 |
| wide, p=8 | 20,000 | 0.582 | 0.016 |
| wide, p=8 | 50,000 | 3.810 | 0.040 |
| chain | 50,000 | 1.456 | 0.051 |
| reversed chain, head fails | 50,000 | 1.191 | 0.035 |
| cycle of n | 20,000 | 1.272 | 0.006 |
| cycle of n | 100,000 | 13.792 | 0.063 |
| cycle of n | 300,000 | 124.745 | 0.228 |

Graphs under about 5,000 tasks see no practical cost. The hidden 350-task test does not
reach this behavior.

**Read only:** `findCycle` recurses once per chain link (line 313). Go stacks grow, so
this is fine at the sizes tested. The reference recurses too.

## Design and structure

**F6. `Execute` is one 222-line function (lines 57-279) (read only). Medium.** It holds
graph building, cycle reporting, the scheduler, final statuses and the return rule.
State lives in about ten closure-captured locals rather than a small struct with
methods. `completeTask` needs a forward declaration (line 142) because the closures
refer to each other. `validate` and `findCycle` show the separation the rest lacks.

**F7. Vestigial and redundant logic (read only). Medium.** None of this changes
behavior, but it forces the reader to prove that it does not:

- The outer `for` at line 194 never loops. The inner loop exits only when
  `completed >= n` or `running == 0`, and lines 227-235 break on both. Line 236 is unreachable.
- Lines 197-200 repeat lines 203-206, which run immediately after.
- Lines 227-235 are two branches with the same body.
- `started[i]` is tested at line 210 and again inside `isReady` at line 131. `status[i] != 0`
  at line 131 is implied by `started`.
- `remainingDeps` (line 131) and the dep-status loop (lines 134-138) both decide readiness.
  The loop alone suffices.
- `indegree` exists only to be copied to `remainingDeps` (line 117).
- The guard at line 170 cannot fire. Each task reaches `completeTask` once.
- `failFast` and `parallelism` (lines 127-128) only rename `opts` fields.

**F8. Unnamed sentinels (read only). Low.** Status `0` means "not finished" (lines 131, 170,
241) with no name. `findCycle` uses raw states 0, 1, 2 (lines 308-321).

**Read only, not a defect:** line 268 uses `%v`, so `errors.Is(err, boom)` is false on the
returned error. The spec requires only `ErrTaskFailed`, and `Report.Errors` keeps the
originals. `%w` twice would be a free improvement.

## Readability

**F9. No comments at all (read only). Medium.** There is no package comment. No exported
identifier has a doc comment, including `Execute`, `Status` and `Options`. The spec's
comments on the constants and fields were dropped. The trickiest facts, such as
decrementing `remainingDeps` on failure (line 189) and relying on a status check to block
dependents, go unexplained.

Names are otherwise clear: `completeTask`, `startTask`, `isReady`, `firstFailure`.

## What is good

- The concurrency model is simple and sound. One mutex guards all state, and one
  scheduler loop waits on one `sync.Cond`. All broadcasts happen under the lock
  (read only; the race and stress runs back this up).
- No ctx watcher goroutine exists, and none is needed. Nothing can start until a
  completion wakes the loop, and `ctx.Err()` is checked before each start. A canceled
  ctx reaches running tasks through `runCtx` (line 111). So nothing can leak.
- Fail-fast is atomic with the failure record (lines 177-185). The returned error names
  the real first failure, not a follow-on `context canceled`. The reference returns only a
  count, which is why it fails `TestEdgeFailFastFirstFailureInReturnedError`. That test
  goes beyond the spec and does not count against the reference.
- `validate` is clean and matches the spec's order exactly (lines 281-305).
- `findCycle` is a correct three-state DFS that reports only the cycle, not the tail.
- Standard library only. Mapping names to indices avoids repeated map lookups in the
  scheduler state.
- The panic message and `Status.String` match the spec exactly.

## Summary of findings

| ID | Finding | Severity | Evidence |
|---|---|---|---|
| F1 | `Goexit` in `Run` hangs `Execute` (reference too) | Low | run |
| F2 | Panic value formatted under `mu` | Low | run |
| F3 | Scheduler O(n^2) | Medium | run |
| F4 | Skip pass O(n^2) at worst | Low | run |
| F5 | Cycle message built with `+=` | Low to medium | run |
| F6 | 222-line `Execute` | Medium | read only |
| F7 | Dead loop and redundant state | Medium | read only |
| F8 | Unnamed sentinels | Low | read only |
| F9 | No doc comments | Medium | read only |
