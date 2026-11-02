# Review notes: tagrle-codec, logtally-cli, agenda-bugfix

| Task | Score | Verdict |
|---|---|---|
| tagrle-codec | 4 | Merge. Correct on all tests. Nits only. |
| logtally-cli | 2 | Do not merge yet. Three real defects outside the hidden tests. Each fix is small. |
| agenda-bugfix | 4 | Merge. All three fixes reach the root cause. Add regression tests. |

Scale: 5 = merge as is, 4 = merge with nits, 3 = sound idea needing rework, 2 = real defect or missed requirement, 1 = nothing usable.

Paths:
- Code: `~/eval/review-b/code/<task>`
- Harness: `harness/` in this directory
- Raw output: `output/tagrle.txt`, `output/logtally.txt`, `output/agenda.txt`, `output/shipped.txt`

All agent code ran only in offline containers (`--network none`). The harness compares against the reference where noted. A match with the reference is not proof of correctness: two logtally defects also exist in the reference.

## tagrle-codec: 4

### What I ran (`output/tagrle.txt`)
- `go vet`: clean. `gofmt -l`: clean. Hidden tests: PASSED 9/9.
- Differential tests against the reference. They compare output bytes, exact error text, nil slice on error, and sentinel match. No mismatches:
  - Decode, every string to length 6 over 14 symbols, and to length 9 over 5 symbols (14,645,647 cases).
  - Decode, every byte pair in six token positions.
  - Decode, every count from 0 to 1100 in ten token shapes.
  - Decode, 2,000,000 random mutations of valid strings.
  - Encode, every string to length 9 over 5 bytes, and every byte pair.
  - Encode, all 256 bytes at run lengths 0-30 and just above each multiple of 997 and 999, up to 3100. This is not every length.
  - Encode, 200,000 random inputs, each also checked by round trip.
  - Native fuzzing, 30 s each: about 22M Decode and 4.8M Encode executions.
- Harness sensitivity: four injected bugs were all caught.
- Speed on 16-64 MiB inputs matches the reference in order of magnitude. Nothing is quadratic.

### Nits
- Ran: `Decode("")` returns a nil slice (`tagrle.go:73`). The reference returns an empty non-nil slice. The spec says "a slice of length 0", so this conforms, but callers cannot use nil to tell it from the error path.
- Read: no doc comments on the package or exported names.
- Read: `fmt.Sprintf` plus a rune loop at `tagrle.go:36-38`. `strconv.AppendInt` is simpler. Encoding 16 MiB of runs of 4 took 152 ms against 43 ms for the reference.
- Read: the guard at `tagrle.go:17-19` is redundant.
- Read: `Decode` is 80 lines, with a 50-line `~` branch and a hand-written count parser at `tagrle.go:128-131`. A helper would shorten it.
- Read: no tests in the snapshot.

## logtally-cli: 2

### What I ran (`output/logtally.txt`)
- `go vet`: clean. `gofmt -l`: clean. Hidden tests: PASSED 9/9.
- 300 random trees with random flags: 0 mismatches with the reference.
- All 28 line-grammar cases and the file-name cases match the reference. I read those results and they agree with the spec.
- No hangs: a FIFO named `.log`, a FIFO as DIR and a symlink to `/dev/zero` all return at once.
- 2,000,000 lines: 0.19 s.

### Confirmed defects

D1. A symlink DIR yields a silent wrong answer. `os.Stat` at `main.go:31` follows the link. `filepath.Walk` at `main.go:42` does not follow it at the root, so the walk sees one non-regular entry.
```
DIR is a symlink to a directory: files=0 lines=0 malformed=0, rc=0
same path with trailing slash:   svc 1 0 0, files=1 lines=1 malformed=0, rc=0
```
The reference has the same defect.

D2. A valid line of 1 MiB or more aborts the whole run. `main.go:64` caps the scanner at 1 MiB. The spec sets no limit.
```
line of 1048575 bytes: svc 2 0 0, files=1 lines=2 malformed=0, rc=0
line of 1048576 bytes: rc=1, logtally: /tmp/t/big.log: bufio.Scanner: token too long
```
The reference passes this case and fails the same way at 16 MiB.

D3. A walk error exits 1 with no message. `main.go:43-45` returns `walkErr` without printing, and `main.go:120-122` exits silently. Run as uid 65534:
```
unreadable subdirectory: agent rc=1 stderr=''
                         ref   rc=1 stderr=logtally: /tmp/t/locked: permission denied
unreadable DIR itself:   agent rc=1 stderr=''
```
The spec names only unreadable `.log` files, so the message text is not specified. An empty failure is still a defect.

D4 (minor). Two CRs get removed. `bufio.ScanLines` already strips one `\r`, and `main.go:67` strips another. The spec removes one, which leaves `svc:\r`, a malformed component.
```
printf '2025-01-01T00:00:00Z INFO svc:\r\r\n': svc 1 0 0, files=1 lines=1 malformed=0
```
The reference has the same defect.

### Nits
- Ran: the unreadable-file message repeats the path (`main.go:57`): `logtally: /tmp/t/secret.log: open /tmp/t/secret.log: permission denied`. This fits the spec's `<path>: <error>` but reads badly.
- Ran: flag errors and `-h` print Go's default `Usage of ...` block, not the spec's usage line, because `flag.Usage` is not set. Exit codes are correct and the spec does not require this.
- Ran: stdout write errors are ignored. With stdout on `/dev/full`, rc=0. The reference does the same.
- Ran: the shipped 2.7 MB binary `logtally` sits in the module root. Its hash equals a fresh build, so it is not stale, but it should not be committed. No `.gitignore`.
- Read: `main` runs 130 lines (`main.go:20-150`), and it holds the line parser inline. A `parseLine` function would make this testable.
- Read: `min` shadows the builtin (`main.go:21`). `filepath.WalkDir` is preferred over `Walk`.
- Read: no tests in the snapshot, and only one comment.

## agenda-bugfix: 4

### What I ran (`output/agenda.txt`)
- `go vet`: clean. `gofmt -l`: clean. Own tests pass. Hidden tests: PASSED 17/17.
- Each symptom, starter then fixed:
  - Symptom 1, Merge: `[10:00-11:00 11:45-13:00]` then `[10:00-13:00]`
  - Symptom 1, Free: `[09:00-10:00 11:00-11:45 13:00-17:00]` then `[09:00-10:00 13:00-17:00]`
  - Symptom 2, Free: `[09:00-09:00 09:30-17:00]` then `[09:30-17:00]`
  - Symptom 3, Parse: `bad span "23:00-24:00"` then `{1380 1440}`
- Bitmap oracle for `Merge`, `Free` and `TotalBusy`. No failures:
  - 142,149 exhaustive cases: every list of up to 3 spans over 7 endpoints. Lists of 1-2 spans ran against 10 days, including degenerate and overlapping days.
  - 200,000 random lists across the full day.
  - The oracle also checks that the input stays unchanged and the result does not alias it.
- Parse oracle. No failures:
  - Every valid start, with every 7th end minute and with `24:00`.
  - A grid of hours 00-99 with 6 minute values.
  - All 256 byte values at each position, plus deletions, insertions and truncations.
  - Exact error text and FormatSpan round trip.
- The same oracle fails on the unfixed starter (all five oracle tests), so it detects these bugs.
- `-race` on the random test passes.
- Removing the clamp at `agenda.go:64-68` still passes every oracle test, as does the reference, which has no clamp.

### Review of the diff (read, from `diff -ru` against the starter)
- `agenda.go:36-38`: Merge extends End only when larger. Root cause of symptom 1.
- `agenda.go:61`: `>=` became `>`. Root cause of symptom 2.
- `clock.go:38`: passes `allowMidnight=true` for the end. Root cause of symptom 3.

### Nits
- Ran: the clamp at `agenda.go:64-68` is unnecessary. It is harmless, but it is five lines the fix does not need.
- Read: no regression tests. `agenda_test.go` is identical to the starter. The spec warns that test files get removed before verification, but a bug fix should still carry tests for the reported symptoms.
- No leftover or duplicated code from the fix.
