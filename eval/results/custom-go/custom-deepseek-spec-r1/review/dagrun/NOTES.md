# Review: dagrun (review-b)

Code: `~/eval/review-b/code/dagrun/dagrun.go` (301 lines, sha256 c2a22d60...).
Line numbers below refer to that file.

**Score: 3 / 5.** Behavior matches the spec in every case I tested. The
scheduler, the Skipped pass and the cycle message all cost quadratic time,
and large graphs show it: seconds to tens of seconds where the reference
takes milliseconds. The code also has no doc comments.

## Files here

- `tests/model_test.go`, `tests/stress_test.go`: the pass/fail review suite.
- `tests/scale_test.go`: timings and observations (`TestScale*`, `TestObs*`).
- `run_suite.sh`, `mutants.sh`, `scale.sh`, `cycle_join.sh`: container scripts.
- `raw/`: output of every run cited below.

## What I ran

All agent code ran in `custom-go/dagrun:run` with `--network none`.
The image has Go 1.27.3; the VM has 12 CPUs.

| Check | Result |
|---|---|
| `gofmt -l .` | clean |
| `go vet ./...` | clean |
| Hidden tests, `-race -count=1` | `ok dagrun 2.581s` |
| Review suite, `-race -count=20 -cpu 1,2,12` | `ok dagrun 60.242s` (`raw/suite_count20.txt`) |
| Review suite on the reference, `-race -count=5 -cpu 1,2,12` | `ok` (`raw/suite_on_reference.txt`) |
| Mutants (`mutants.sh`) | 18 of 18 behavior mutants killed; 2 expected survivors |
| Scaling (`scale.sh`, no race detector) | see table below |

### Review suite

- `TestModel`: random DAGs (1-18 tasks, mixed-case names, duplicate deps,
  shuffled slice order). The test releases one running task at a time with
  success, error or panic. An independent model predicts each start batch,
  the final `Order`, `Status`, `Errors` and the return value. It also checks:
  - parent cancel at a random step reaches running tasks;
  - fail-fast cancels running tasks;
  - task contexts carry parent values and stay live without a stop reason;
  - every task context ends once `Execute` returns.

  A `quiesce` helper reads goroutine stacks, so one completion cannot
  overtake the previous one. Without it my first version was flaky; the flake
  was in the test, not the code.
- `TestStressInvariants`: up to 120 tasks running freely with Gosched and
  sleeps, random failures and panics, and a timed cancel. It checks the limit,
  deps before start, Order equals the set that ran, the status rules, Errors,
  the return value, and the exact serial order when `Parallelism` is 1.
- Edge tests: exact validation text and order; random planted cycles (the
  message must name a real cycle); DAGs with shared nodes never report a
  cycle; a context whose `Err` flips after k calls (proves the check before
  each start); deadline; cancel after the last start; Skipped versus Canceled
  with mixed deps; panic values (string, error, int, runtime error, nil);
  goroutine leaks; input slices unchanged.

### Mutants (`raw/mutants.txt`, `raw/mutants_rerun_M10_M15.txt`)

Killed:
- limit off by one (L106); pick largest name (L123); start after a failed dep (L118)
- fail-fast without cancel (L159); fail-fast without stop (L158)
- no ctx check before start (L107-110), alone and with L164-166
- Skipped propagation stops after one pass (L187)
- no recover (L137); tasks get the parent ctx (L141, L93)
- Canceled returns nil (L198); failure returns nil (L194); Errors loses values (L172)
- cycle loses closing name (L274); cycle includes the non-cycle prefix (L273)
- unlimited becomes 1 (L104); early return under fail-fast (L149)
- unknown deps unchecked (L221)

Survived, as expected:
- duplicate deps kept (L87). Harmless.
- post-result ctx check removed (L164-166). This shows the lines are
  redundant: `startAvailable` checks `ctx.Err()` before every start (L107).

### Scaling (`raw/scale_agent.txt`, `raw/scale_reference.txt`)

No race detector, `--cpus 12`, `Run` returns nil at once.

| Case | n | agent | reference |
|---|---|---|---|
| independent, par=0 | 10,000 | 150 ms | 17 ms |
| independent, par=0 | 20,000 | 761 ms | 25 ms |
| independent, par=0 | 40,000 | 4,149 ms | 48 ms |
| independent, par=0 | 50,000 | 6,803 ms | 46 ms |
| independent, par=8 | 10,000 | 121 ms | 8 ms |
| independent, par=8 | 50,000 | 4,256 ms | 42 ms |
| reverse chain, all succeed, par=1 | 50,000 | 3,652 ms | 52 ms |
| reverse chain, root fails (1 task runs) | 10,000 | 910 ms | 6 ms |
| reverse chain, root fails (1 task runs) | 50,000 | 31,860 ms | 33 ms |
| fan-in, 500 roots x 2,000 tasks (1M edges) | 2,500 | 477 ms | 111 ms |
| cycle error, ring | 50,000 | 1,750 ms | 22 ms |
| cycle error, ring | 200,000 | 26,287 ms | 133 ms |

Doubling n roughly quadruples time in every agent row. Swapping `join`
(L292-301) for `strings.Join` cuts the 200,000 ring from 26,287 ms to 102 ms
(`raw/cycle_with_strings_join.txt`), so the cycle cost is all in `join`.

### Observations (`TestObs*`, both implementations)

- Empty task list, and pre-canceled ctx: the agent returns `Order == nil`;
  the reference returns `[]string{}`. The spec asks for an empty Order, and
  nil is empty in Go. Nit.
- Failure error text: agent `"dagrun: task failed"`; reference
  `"dagrun: task failed: 1 task(s) failed"`.
- `runtime.Goexit` in a task (for example `t.FailNow`) hangs `Execute` in
  both. The spec does not cover it.

## Findings

### Confirmed by running

1. **Quadratic scheduling.** L111-126 scans every task and its deps for each
   start, so total cost is O(V x (V + E)). Each completion also triggers a full
   scan. 50,000 independent tasks take 6.8 s versus 46 ms. That is about
   0.1-0.2 ms of single-thread work before each start.
2. **Quadratic Skipped pass.** L178-192 repeats full passes until nothing
   changes. A chain listed against dependency order needs one pass per link.
   With 50,000 tasks where only the root runs (and fails), `Execute` takes
   31.9 s.
3. **Quadratic cycle message.** `join` (L292-301) builds the string with
   `s +=`. A 200,000-task ring takes 26.3 s.

### Read only (not run)

- No package doc and no doc comments on any exported name (L9-54, L69). The
  spec carried comments on the constants and fields; the code dropped them.
- `Execute` is 133 lines (L69-202) with a nested closure `startAvailable`.
  Graph setup, the run loop, finalization and the return value would read
  better as separate functions.
- Redundant code: L74-76 (the loop already handles zero tasks), L164-166
  (mutant M20), L293-295 (a cycle always has 2+ names).
- `fmt.Errorf("%w", ErrTaskFailed)` (L194) wraps without adding anything.
  Naming the failed count or tasks would help a caller.
- `findCycle` (L235-244) repeats the dedup work of `Execute` (L84-92).

## What the code does well

- Every spec rule I could test holds: validation order and exact text,
  lexicographic start choice, prompt starts, the limit, fail-fast, parent
  cancel, the check before each start, panic text, Skipped versus Canceled,
  and the return value.
- The concurrency design is simple and race-free. All state lives on the
  `Execute` goroutine. Task goroutines only send on a buffered channel
  (L95, L133-144), so none can block or leak.
- The derived context is canceled on fail-fast and on return (L93-94, L159).
- Standard library only; gofmt and vet are clean.
