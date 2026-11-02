# Run and code review: custom-deepseek-spec-r1

This run repeats [custom-deepseek-fp4-r1](../custom-deepseek-fp4-r1/REVIEW.md) with today's speed work on. The build, tasks, harness and settings are the same: 128K context, 16K output, temperature 1.0, timeout multiplier 2.

The server ran with:

```
DEEPINFER_ENABLE_MTP_VARLEN=1 DEEPINFER_ASYNC_EXPERTS=1 DEEPINFER_NO_INDEX_EVAL=1 DEEPINFER_SMALL_BATCH=8 \
  ./run-server.sh --cache-gb 90 --max-prompt-tokens 147456
```

That means speculative decoding (DSpark), the one-kernel Sinkhorn, `async_eval`, no indexer eval, and the small-batch path ([PERFORMANCE.md](../../../../PERFORMANCE.md)).

## 1. Results

| Task | Tests, before | Tests, now | Agent min, before | Agent min, now | Output tokens, before | Output tokens, now | Score, before | Score, now |
|---|---|---|---:|---:|---:|---:|---:|---:|
| rowql | 22/23 | **23/23** | 75 | 51 | 34,699 | 27,278 | 2 | 2 |
| dagrun | 20/20 | 20/20 | 50 | 30 | 26,636 | 16,676 | 3 | 3 |
| tagrle-codec | 9/9 | 9/9 | 12 | 12 | 6,194 | 8,930 | 4 | 4 |
| logtally-cli | 9/9, timed out | 9/9 | 30 | 7 | 7,540 | 4,702 | 3 | 2 |
| agenda-bugfix | 17/17 | 17/17 | 9 | 5 | 4,046 | 2,979 | 4 | 4 |
| **Total** | 4/5 | **5/5** | 176 | 105 | 79,115 | 60,565 | | |

Sources: `python3 -I ~/eval/bin/tb-table.py` on the VM, and the task folders here.

## 2. Speed

Decode speed comes from the server logs: [server-eval-spec-go.log](../../../../server/logs/server-eval-spec-go.log) for this run, and [server-eval-fp4-go.log](../../../../server/logs/server-eval-fp4-go.log) and [server-eval-fp4-go-easy.log](../../../../server/logs/server-eval-fp4-go-easy.log) for the baseline. It counts every generated token, including responses that hit the token limit.

| Tasks | Decode tok/s, before | Decode tok/s, now | Decode min, before | Decode min, now |
|---|---:|---:|---:|---:|
| rowql, dagrun | 9.96 | 15.30 | 109.6 | 65.8 |
| three easy tasks | 9.89 | 14.78 | 111.4 | 18.8 |

- **Decode is about 1.5x faster.** It's 16–17 tok/s on short prompts, and 13 on prompts above 32K.
- **Agent time overstates the gain.** The server's default `max_tokens` is 4096, and Terminus-2 sends none. A response that hits that limit is thrown away. The baseline lost 74.6 decode minutes to 11 such responses, 68.4 of them on the easy tasks. This run lost 19.5 minutes to 4. That luck accounts for much of the time saved on the easy tasks.
- **Behaviour looks unchanged.** Steps per run were 124 against 136, and median output per step was similar.

## 3. The code reviewed

The harness doesn't keep a task's final files. We rebuilt the code by replaying each agent's commands in fresh offline containers ([replay scripts](review/replay/), [code](review/code/)). All five replays reproduce the recorded hidden-test results.

Two replay details mattered for `rowql`:
- The agent's terminal ate tabs, and its shell had no Go on the `PATH`. The first replay kept both, so a Python edit missed its target and the build failed.
- With tabs removed and the session's `PATH`, the replay gives 23/23 ([replay-rowql.sh](review/replay/replay-rowql.sh)).

Method: three Claude subagents reviewed the code, one each for `rowql` and `dagrun`, and one for the easy tasks. They saw the spec, the hidden tests, the reference and the code. They didn't know which run produced the code, and they didn't see the earlier review. They wrote break tests and ran them in offline containers. I reran the main findings myself ([script](review/lead/rerun.sh), [output](review/lead/rerun-output.txt)). A person hasn't reviewed this code.

## 4. rowql: 2 of 5

The reviewer's notes are in [review/rowql/NOTES.md](review/rowql/NOTES.md). The rubric gives a 2 for any real spec defect. This one is narrow, and the fix is one call.

Confirmed by my rerun:
- **A duplicate `keep` name is checked at run time.** The spec makes it a syntax error. An earlier failure hides it: `from nosuch | keep a, a` reports an unknown table. The reviewer's fuzzing put all 593 differences from the reference, out of 60,031 queries, down to this.
- **The error for several unknown columns varies between runs.** It ranges over a map. Across 20 runs: `zz1` 14 times, `zz2` 3, `zz3` 3.
- **The baseline's bugs are gone.** `not null` gives `true`, a lone bool in `min` gives a type error, and sorting is fast. A reversed sort took 0.024 s at 50,000 rows and 0.096 s at 200,000, against 5.8 s at 50,000 before.

Reported by the reviewer, not rerun by me:
- A NUL byte in a text cell can merge two groups.
- A nil `*Table` entry panics.
- The code has dead code (an unused O(n²) sort, among others), many bare errors, duplicated compare logic, and one doc comment in 72 functions.
- All 35 CLI edge cases match the reference on exit code and output.

## 5. dagrun: 3 of 5

The reviewer's notes are in [review/dagrun/NOTES.md](review/dagrun/NOTES.md). The reviewer found no spec violation. A model test and a stress test passed at `-race -count=20 -cpu 1,2,12`, and they killed 18 of 20 mutants. The two survivors are harmless.

Confirmed by me:
- **The scheduler is quadratic.** The baseline's timing test ([wide_test.go](../custom-deepseek-fp4-r1/review/lead/wide_test.go)) gives 0.13 s at 10,000 tasks, 0.58 s at 20,000 and 2.5 s at 40,000. The baseline's code gave 0.15, 0.57 and 2.3.

Reported by the reviewer, not rerun by me:
- The Skipped pass is quadratic. A 50,000-task chain with a failing root took 31.9 s, against 0.033 s for the reference.
- The cycle message builds with `+=`: 26.3 s for a 200,000-task ring, against 0.13 s.
- `Execute` is 133 lines, and there are no doc comments.

## 6. Easy tasks

The reviewer's notes are in [review/easy/NOTES.md](review/easy/NOTES.md).

| Task | Score | Verdict |
|---|---:|---|
| tagrle-codec | 4 | merge, nits only |
| logtally-cli | 2 | changes |
| agenda-bugfix | 4 | merge, add regression tests |

- **tagrle-codec:** no defect in exhaustive, differential and fuzz tests. It has no doc comments and no tests.
- **logtally-cli:** a valid line of 1 MiB or more aborts the whole run (confirmed by my rerun). Walk errors exit 1 with no message. A symlinked DIR gives `files=0`, as in the reference. The baseline review gave this task a 3. That reviewer didn't report the 1 MiB limit, so the lower score may reflect a stricter review rather than worse code.
- **agenda-bugfix:** each symptom got a root-cause fix, in about nine changed lines. No regression tests were added.

## 7. Verdict

The speed work didn't hurt this sample. Every task passed, including the one the baseline missed, and the scores match the baseline within one point in both directions. Decode ran 1.5x faster in real sessions.

This is one run per task at temperature 1.0, so it can't show small quality changes. The token-level quality check is in [PERFORMANCE.md](../../../../PERFORMANCE.md).

Omitted from this folder: the `logtally` binary the agent left in its module, and the `rowql` reviewer's 15 MB of fuzz output. Both remain on the VM under `~/eval/review-b/`.
