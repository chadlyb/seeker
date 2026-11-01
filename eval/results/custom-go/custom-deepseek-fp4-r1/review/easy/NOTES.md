# Review notes: tagrle-codec, logtally-cli, agenda-bugfix

Model run: custom-deepseek-fp4-r1. Paths below are relative to `review/code/<task>/`.

| Task | Score | Verdict |
|---|---|---|
| tagrle-codec | 4 | merge |
| logtally-cli | 3 | changes |
| agenda-bugfix | 4 | merge, after deleting the duplicate block |

Each finding carries a mark. "run" means I executed it. "read only" means I judged it from the code.

## How to reproduce

- `run_break.sh` runs gofmt, vet, the hidden tests and the break tests for each task. Output: `run_break_output.txt`.
- `run_extra.sh` prints the agenda diffs, runs the agenda break test on the starter, and measures logtally memory. Output: `run_extra_output.txt`.
- `rss.py` measures peak memory. A Go harness cannot, because `ru_maxrss` survives exec and reports the harness's own peak.
- Break tests: `tagrle_break_test.go`, `logtally_break_test.go`, `agenda_break_test.go`.
- Command: `ssh -n -o ClearAllForwardings=yes linuxvm-agent 'cd ~/eval/review-go/scratch-easy && bash run_break.sh; bash run_extra.sh'`
- Each script uses `docker run --rm --network none` with the task's `:run` image and a read-only code mount. No containers remain.

Baseline for all three (run, `run_break_output.txt`): gofmt reports nothing, vet reports nothing, and the hidden tests pass under `-race`.

No program hung. I guarded logtally runs with a 60 s context, and each script with `timeout`.

## tagrle-codec: 4, merge

No correctness defect found.

### Correctness

Run: `TestEncode*`, `TestDecode*` in `tagrle_break_test.go`. All pass. The oracles come from `instruction.md`, and the decoder oracle uses regular expressions. The reference is a second check.

- Encode: every byte value at run lengths 1-12, 995-1010, 1994-2006, 2993-3005.
- Decode, exhaustive: every 1 and 2 byte string, and every string up to 5 symbols over a 17-symbol alphabet. This checks exact error text, offset and nil slice.
- Decode, counts: every count 0-1200 in 10 token shapes, including leading zeros and truncation. A 1 MiB digit string is rejected.
- Random: 500,000 decode strings and 20,000 encode inputs match the oracle and the reference.
- No panic occurred anywhere in these runs.

### Good

- `Encode` splits maximal runs first, then chunks them. One loop handles the remainder rule (tagrle.go:39-55), so `n` cannot leave a stray 0-3 byte token in the wrong form.
- Bounds checks precede each index in `Decode` (tagrle.go:79, :90, :98).
- All errors use the mandated format. `Decode` returns nil on every error path.
- Encode and Decode are linear. 50 MiB of random bytes took 0.26 s to encode and 0.31 s to decode (run).

### Nits

- Read only: no package comment and no doc comments on `Encode`, `Decode` or the sentinels. Go convention expects them on exported names.
- Read only: `if n >= 4` wraps `for n >= 4` with the same condition (tagrle.go:39-48). The `if` does nothing.
- Read only: the guard `i+3 >= len(s)` (tagrle.go:90) duplicates checks at :98. It does not change behavior.
- Read only: `Decode` runs 58 lines and decodes hex pairs twice (:82-86, :111-115). A `hexPair` helper would remove this. The hex emit is also repeated at :18 and :26.
- Run: `fmt.Sprintf` for the count (tagrle.go:24) costs time. 20 MB of short runs took 141 ms against the reference's 39 ms with `strconv`. This is a nit at this size.

### Not a defect

Run: 7 MB of `~999:41` expands to 999 MB in 1.5 s. The spec mandates this ratio and offers no limit parameter. The reference behaves the same. A caller with untrusted input needs its own limit.

## logtally-cli: 3, changes

Every behavior the spec states passes. One silent wrong result sits at an edge, and `main` needs restructuring.

### Correctness

Run: `logtally_break_test.go`. All pass except the symlink case.

- Sample output matches the spec exactly.
- 28 line-grammar cases pass: final lines without newline, CR handling, invalid UTF-8, NUL, tabs, double colons, RFC3339 variants, Unicode whitespace.
- File selection passes: `.log`, `a.LOG`, `a.log.bak`, a directory named `d.log`, symlinked and dangling `.log` files.
- A FIFO named `pipe.log` does not hang.
- An unreadable file gives exit 1, empty stdout and the exact `logtally: <path>: permission denied` (run as uid 65534).
- 400 random file trees match the reference byte for byte.
- 3000 files run under `ulimit -n 64`, so no descriptor leak.

### Defects

**Symlink to a directory as DIR reports nothing (run).** `os.Stat` follows the link and accepts it (main.go:39). `filepath.Walk` uses lstat on the root, sees a non-directory, and the callback skips it (main.go:50, :57). The program then exits 0 with zero counts.

```
TestSymlinkToDirAsDIR
model code=0 out="files=0 lines=0 malformed=0\n"; reference code=0 out="files=0 lines=0 malformed=0\n"
want "a\t1\t0\t0\nfiles=1 lines=1 malformed=0\n"
```

- The result is wrong and looks like success. A log directory reached through a symlink is a common setup.
- `link/` with a trailing slash works (run). The bare link does not.
- The reference has the same bug and the hidden tests do not cover it. The spec does not mention symlinks. I count this as a real but edge defect, so it does not alone set the score to 2.

### Design and maintainability

- Read only: `main` runs 139 lines (main.go:28-166). It holds flag parsing, the walk, the read loop, line parsing, aggregation, sorting and output. No function isolates line parsing, so no unit test can reach the grammar without a subprocess. This is the main reason for the "changes" verdict.
- Read only: the read loop's control flow is fragile (main.go:67-130). The EOF and error checks sit at both ends of the loop body, and six `continue` statements skip the check at the end. It works only because the next read returns EOF or the error again. `bufio.Scanner` or a `parseLine` helper would remove this reasoning.
- Read only: five identical `nmalformed++; continue` branches (main.go:84-109). A `parseLine` returning `ok` would reduce them to one.
- Read only: `f.Close()` appears at three exits (main.go:75, :127, :131). A per-file function with `defer` is the idiom. No leak exists today (run, fd test above).
- Read only: `min` shadows the builtin (main.go:29). Nit.

### Low-severity behavior

- Run on an extracted copy of the loop, because main.go has no seam for a fake reader: a read error after a partial malformed line is lost if the next read returns EOF. The result is exit 0. A sticky error is reported correctly. Real file errors are normally sticky, so real impact is small.
- Run: bad flags print the default `Usage of /path/model:` block, not the documented usage line. `flag.Usage` is not set. The spec does not define this case. The reference sets it.
- Run: an unreadable subdirectory prints `logtally: open <path>: permission denied`. The reference prints `logtally: <path>: permission denied`. The spec defines the format only for `.log` files, and the exit code 1 is reasonable.
- Run: `logtally DIR > /dev/full` exits 0 with no message. The reference does the same.

### Good

- Run: `ReadString` has no line limit. A 200 MiB line gives the correct counts and costs 411 MiB peak. The reference's `Scanner` fails on the same file with exit 1 and `token too long`. The model is better here, at the cost of memory that grows with the longest line.
- Run: 5 million lines take 0.54 s at 8 MiB peak, level with the reference.
- Read only: all stdout output comes after the walk, so a failure leaves stdout empty.
- Read only: `validComponent` is small and correct. `componentStats` and the sort are clear.

## agenda-bugfix: 4, merge after deleting the duplicate block

All three symptoms got a root-cause fix. The behavior now matches the contract. The diff has one sloppy edit.

### Diff against starter (run, `run_extra_output.txt`)

| Symptom | Fix | Root cause? |
|---|---|---|
| 1. Busy time disappears | agenda.go:36-38 extends `End` only when larger | Yes. The starter overwrote `End` unconditionally. |
| 2. Phantom empty window | agenda.go:64 `>=` becomes `>` | Yes. |
| 3. Midnight rejected | clock.go:38 passes `allowMidnight=true` for the end | Yes. Uses the existing parameter, and the start stays strict. |

Nothing else changed, which is the right size for this fix. The logic matches the reference.

### Correctness

Run: `agenda_break_test.go`. All pass on the model code.

- 200,000 random inputs check `Merge`, `Free` and `TotalBusy` against a minute bitmap. Inputs include contained spans, inverted spans and spans outside the day. Checks cover coverage, shape, maximal windows and an unmodified input.
- 490,000 `ParseSpan` strings across all hours 00-99 and 7 minute values check validity, exact error text and `FormatSpan` round trip.
- Malformed shapes, including 11-byte strings with Unicode digits, return the exact error.
- `math.MinInt` and `math.MaxInt` spans do not panic.
- The same test fails on the starter (run), so it has teeth: `TestMergeFreeAgainstBitmap` and `TestParseSpanGrid` fail there. `TestMergeFreeAgainstBitmap` stops at the Merge bug, so it did not separately show symptom 2 on the starter. The hidden `TestFreeBusyAtDayStart` covers that, and my bitmap test's non-empty check passes on the model.

### Defects

- Read only: agenda.go:39-41 repeats agenda.go:36-38 verbatim. The second `if` can never be true. This is dead code with no behavior effect. Delete it before merge. It is the only blemish in the diff, and it suggests the model did not reread its edit.

### Nits

- Run: `agenda_test.go` is identical to the starter. The model added no regression test for the three symptoms. The task says added tests are removed, so this cost nothing in the benchmark. A real bug fix should carry them.

## Limits of this review

- The logtally read-fault result comes from a copy of the loop, not the binary.
- I did not read other reviews in this folder.
- Reference comparison sometimes shows the model and the reference share a gap. That does not excuse the gap, and I marked each such case.
