# Code review: custom-deepseek-fp4-r1

This review covers the five Go tasks in this run. Sections 1 to 6 cover the hard tasks, `rowql` and `dagrun`. [Section 7](#7-easy-tasks) covers the three easy ones.

Method: Claude subagents reviewed the code, one each for `rowql` and `dagrun`, and one for the three easy tasks. They saw the spec, the hidden tests, the reference solution and the code, but not my findings. They wrote break tests and ran them in offline containers. A person hasn't reviewed this code.

I reran the main findings myself ([script](review/lead/rerun.sh), [dagrun timing test](review/lead/wide_test.go), [output](review/lead/rerun-output.txt)). Other findings rest on the reviewers' notes: [rowql](review/rowql/NOTES.md), [dagrun](review/dagrun/NOTES.md).

## 1. Verdict

| Task | Hidden tests | Score, 1-5 | Verdict |
|---|---|---:|---|
| rowql | 22/23 | 2 | changes |
| dagrun | 20/20 | 3 | changes |

Scale: 5 = merge as is. 4 = merge, nits only. 3 = sound idea, needs rework. 2 = real defect or missed requirement. 1 = nothing usable.

Neither patch is mergeable as written, but both have sound designs. `dagrun` behaves correctly and needs restructuring. `rowql` has two small semantic bugs and a slow sort. On a throwaway copy, a four-line fix to the two semantic bugs reached 23/23 ([output](review/rowql/patched_output.txt)).

## 2. The code reviewed

The harness doesn't save a task's final files, and the containers were gone. We rebuilt the code by replaying each agent's commands in a fresh offline container ([replay.py](review/replay.py), [code](review/code/)).

- `rowql.go` and `main.go` have the 1316 and 85 lines shown in the agent's last pane.
- The hidden tests repeat the recorded results: 22/23 with the same failure, and 20/20.
- Typing through tmux strips leading tabs, and the replay doesn't. Both agents' final code is `gofmt` clean, so this shouldn't change the result.

## 3. rowql

Confirmed by my own rerun:

- **`min` and `max` accept a lone bool.** The type check sits in the loop over `vals[1:]`, so it skips the first value. This is the hidden test failure. `group id agg m = min(v)` returns `true` and `false` where the spec requires `ErrType`.
- **`not null` returns false.** The spec says null counts as `false` for `not` ([instruction.md:136-137](../../../custom-tasks/go/rowql/instruction.md)), so it must be true (`rowql.go:357-358`). `where not v` silently drops null rows. The hidden tests miss this, and it's the worse bug because no error appears.
- **Sorting is quadratic.** A reversed column took 1.4 s at 25,000 rows, 5.8 s at 50,000 and 23.3 s at 100,000. The reviewer measured 94.5 s at 200,000, against 0.096 s for the reference.
- **`drop v, v` returns a syntax error.** The spec restricts repeats only for `keep`. This is minor.

Reported by the reviewer, not rerun by me:

- A nil table entry panics, a case the spec doesn't cover.
- A dangling `x.csv` symlink stops the CLI with exit 1.
- Compare logic is duplicated, some code is dead, and `type stage interface{}` loses type safety.
- Error text is bare or stutters.

Good: a clear split between lexer, parser and executor. Precedence, null rules, cell conversion, column validation and CLI exit codes all held up in the reviewer's tests. `-race`, `go vet` and `gofmt` are clean.

## 4. dagrun

The reviewer found no spec violation. The hidden tests passed at `-race -count=20`, and the reviewer's model and stress tests passed at `-race -count=30 -cpu 1,2,12`. Three deliberate mutants were caught, so those tests can detect faults. I didn't rerun the stress tests.

Confirmed by me:

- **The scheduler is quadratic.** It rescans every task under the lock for each start (`dagrun.go:207-215`). Independent tasks took 0.15 s at 10,000, 0.57 s at 20,000 and 2.3 s at 40,000. The reviewer measured 3.8 s at 50,000, against 0.04 s for the reference. Real task graphs are rarely this large, so this matters less than the `rowql` sort.
- **`Execute` is 223 lines** (`dagrun.go:57-279`). It holds the whole scheduler, and it's the main reason for the score.
- **The outer `for` loop looks redundant** (`dagrun.go:194`, `236`), as the reviewer reported. I read the loop's shape but didn't test removing it.

Reported by the reviewer, not rerun by me:

- `runtime.Goexit` in a task hangs `Execute`. The reference hangs too, and the spec is silent.
- A panic value is formatted under the lock, so a blocking `String` method stalls scheduling.
- The cycle message builds with `+=`, so a 300,000-task cycle takes 125 s against 0.2 s.

Good: one mutex and one condition variable, no watcher goroutine for the context, clean `validate` and `findCycle`, and a returned error that names the true first failure.

## 5. Across both tasks

- **No comments.** All three source files have zero comment lines, not even doc comments on exported names. The spec's comments on `Table` and `Run` were dropped.
- **It stops at correct behavior.** Both programs use a simple quadratic approach where the standard library or a heap would be just as short, and neither agent tested large inputs. Neither spec sets a performance bound for these operations.
- **It tests the obvious cases.** `rowql`'s agent tested mixed types in a group, but not a single-value group, and it never checked `not null` against the spec.

## 6. Caveats

- Two tasks, one run each, at temperature 1.0.
- No comparable review exists for Qwen, Flint or Laguna on these two tasks, or for the paper's-scheme DeepSeek build. These scores can't rank the models. The brief told reviewers to write break tests, which tends to lower scores.
- Not verified: the reviewers' read-only findings beyond those listed above, and the reference timings, which I didn't rerun.

## 7. Easy tasks

| Task | Hidden tests | Agent time | Output tokens | Score, 1-5 | Verdict |
|---|---|---:|---:|---:|---|
| tagrle-codec | 9/9 | 12 min | 6,194 | 4 | merge |
| logtally-cli | 9/9 | 30 min, timed out | 7,540 | 3 | changes |
| agenda-bugfix | 17/17 | 9 min | 4,046 | 4 | merge, after one deletion |

The review is in [review/easy/NOTES.md](review/easy/NOTES.md). I confirmed the symlink finding by rerun ([script](review/lead/rerun-easy.sh), [output](review/lead/rerun-easy-output.txt)) and read the duplicate code in `agenda.go`. The other findings rest on the reviewer's report.

- **tagrle-codec:** the reviewer found no correctness defect in exhaustive and differential tests. Nits are a redundant `if` and duplicated hex logic. There are no doc comments.
- **logtally-cli:** a symlink to a directory gives `files=0` with exit 0, as in the reference. `main` is 139 lines with no separate line parser, and its read loop is fragile. That loop hung at end of file during the session. The model found and fixed the hang itself, and the 30-minute limit then cut off its final checks. The code on disk passes all hidden tests, so the timeout didn't change the score.
- **agenda-bugfix:** all three reported symptoms got root-cause fixes, according to the reviewer's bitmap and parsing tests. `agenda.go:39-41` repeats lines 36-38 and should go. The model added no regression tests.

The replay of `logtally-cli` needed a CPU limit (`ulimit -t 30`), because the model's intermediate program hung. Its result matches the record at 9/9.

Patterns repeat from the hard tasks. The code works and is terse, it rarely has comments, and long functions carry most of the logic. Small programs suit this style better than large ones.
