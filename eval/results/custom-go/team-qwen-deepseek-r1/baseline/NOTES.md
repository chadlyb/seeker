# Defect baseline: team-qwen-deepseek-r1, Go tasks

This file lists verified defects in three AI-written Go programs: `rowql`, `dagrun` and `tinyvm-interp`.
Paths are relative to `writer-code/<task>/`. "Spec" means `custom-tasks/go/<task>/instruction.md`.
"Run" means a test or command reproduced the defect. "Read only" means nobody executed it.

## Summary

| Task | Score | Verdict | High | Medium | Low |
|------|-------|---------|------|--------|-----|
| rowql | 2 | Real defects. Two missed requirements. Both fixes are small. | 0 | 2 | 6 |
| dagrun | 4 | Merge with nits. Core semantics match the reference. | 0 | 0 | 2 |
| tinyvm-interp | 4 | Merge with nits. One whitespace deviation, shared by the reference. | 0 | 0 | 1 |

No task has a high-severity defect. All hidden tests pass, and I re-ran them to confirm
(`go test -race -count=1 ./...`, with the test files placed as `test.sh` places them for rowql).

Severity follows the brief:

- High: silent wrong result or crash on valid use.
- Medium: wrong result on an edge case the spec covers.
- Low: minor.

Defect ids R3, R4, R5, D2 and T1 carry a caveat. The reference shares or supports the behavior, or the spec is ambiguous.
Each entry states this, so a later reader can discount them.

## rowql

### R1. Chained comparisons fail with a syntax error

- File: `parser.go:449-475`. `parseComparison` returns after one operator. It has no loop.
- Trigger: `from orders | where amount < 100 = true | keep customer`
- Expected: Spec line 95: "binary operators are left-associative". Comparison is a binary level (spec line 101). The query parses as `(amount < 100) = true`. The reference prints a header and 5 rows.
- Actual: `rowql: syntax error: trailing tokens after stage`, exit 1. The error class is also wrong for `1 < 2 < 3`: the spec gives `ErrType` (bool against number), and the code gives `ErrSyntax`.
- Severity: medium. Type: spec violation. Status: run.
- Evidence: `raw/rowql-final.txt`, `raw/rowql-diff.txt` (`TestHand`, `TestDiffChained`).

### R2. The CLI loads non-regular files, and a FIFO hangs it

- File: `cmd/rowql/main.go:62`. The filter uses `entry.IsDir()` instead of a regular-file check. `main.go:70` then calls `os.ReadFile`.
- Expected: Spec line 175: "every regular file directly in `DIR` whose name ends in `.csv`". Other directory entries must be ignored.
- Severity: medium. Type: spec violation. Status: run (`rowql/cli_break.sh`, `raw/rowql-cli.txt`).

| Entry in DIR | Query | Actual | Reference |
|---|---|---|---|
| FIFO `p.csv` | `from ok` | Blocks forever. `timeout 3` kills it, rc=124. | rc=0, prints `ok` |
| Dangling symlink `x.csv` | `from ok` | rc=1, `rowql: dang/x.csv: open dang/x.csv: no such file or directory` | rc=0, prints `ok` |
| Symlink to a directory `x.csv` | `from ok` | rc=1, `rowql: lnkd/x.csv: read lnkd/x.csv: is a directory` | rc=0, prints `ok` |
| Symlink to a file `sym.csv` | `from sym` | rc=0, loads the table | rc=1, unknown table |

### R3. A zero-column table with rows loses its data rows on the CLI

- File: `cmd/rowql/main.go:39-41`. The zero-column branch writes one record and skips `result.Rows`.
- Trigger: `rowql -d d 'from t | drop a, b'` on a table with 2 rows.
- Expected: Spec line 181: "the header row, then every data row". Spec line 183 says "a table without columns prints a single empty line". The two sentences conflict for this case. The reference prints the header line and both rows, and the library keeps 2 rows in both programs.
- Actual: bytes `\n`. Reference: `\n\n\n`. (`od -c`, re-run by hand. `raw/rowql-cli.txt` strips trailing newlines, so it cannot show this.)
- Severity: low. Type: spec violation, ambiguous spec resolved by the reference. Status: run.

### R4. Number cells that overflow float64 become `+Inf`

- File: `rowql.go:73`. The code discards the `strconv.ParseFloat` error.
- Trigger: a cell of 400 nines, then `from x | group v agg n = count()`.
- Expected: Spec line 51 says the cell is a number "via `strconv.ParseFloat`". That call fails here. Spec lines 55-57 say output is formatted from the value. The reference treats the cell as text and keeps the digits.
- Actual: `[[+Inf 1] [-Inf 1]]`. The original digits are lost silently.
- Severity: low (needs 309+ digit input). Type: robustness, ambiguous spec. Status: run (`TestLibraryProbes`).

### R5. Multi-column group keys can collide on text with NUL bytes

- File: `eval.go:459-460`. The key is `\x00`, kind byte, then value, with no length or escaping.
- Trigger: rows `("a\x00\x03b", "c")` and `("a", "b\x00\x03c")`, then `group p, q agg n = count()`.
- Expected: Spec lines 152-154: rows group "by the values of the group columns". These values differ.
- Actual: one group with n=2. The second row's values vanish.
- Reference: has the same flaw. A row pair tuned to its key format also merges.
- Severity: low. Type: spec violation. Status: run (`TestLibraryProbes`).

### R6. A nil table in the map panics

- File: `eval.go:19-24`. The check is `ok`, then it dereferences `tbl`.
- Trigger: `Run("from x", map[string]*Table{"x": nil})`
- Expected: Spec line 120 names `ErrUnknownTable` "if missing". The reference returns `rowql: unknown table "x"`.
- Actual: `runtime error: invalid memory address or nil pointer dereference`.
- Severity: low (arguably caller misuse). Type: robustness. Status: run.

### R7. Flag errors print the Go default usage text

- File: `cmd/rowql/main.go:15-16`. The code does not set `flag.Usage`.
- Trigger: `rowql -d` (the query is missing as well), `rowql -x 'from t'`, `rowql -h`.
- Expected: Spec line 180: if QUERY "is missing ... print `usage: rowql [-d DIR] QUERY` to stderr, exit 2". The spec covers only the positional cases, so only `rowql -d` is a direct violation.
- Actual: exit 2, but stderr is `flag needs an argument: -d`, `Usage of /tmp/cand:` and the flag list. The required line never appears. The reference prints it.
- Severity: low. Type: spec violation for `rowql -d`. Status: run.

### R8. Output write failures exit silently

- File: `cmd/rowql/main.go:48-50`. It exits 1 and prints nothing.
- Trigger: `rowql -d /app/data 'from orders | take 1' > /dev/full`
- Expected: The spec does not cover this case. A CLI should report why it failed. The reference prints `rowql: write /dev/stdout: no space left on device`.
- Actual: rc=1, empty stderr.
- Severity: low. Type: robustness. Status: run.

## dagrun

### D1. Each task start re-sorts the whole ready list

- File: `dagrun.go:176`. `sort.Strings(ready)` runs before every start, so a large ready set costs quadratic time.
- Trigger: 100,000 tasks with no dependencies.
- Expected: The spec sets no performance bound.
- Actual (`raw/dagrun-perf.txt`):

| Tasks | Parallelism | Candidate | Reference |
|---|---|---|---|
| 20,000 | none | 412 ms | 27 ms |
| 20,000 | 1 | 544 ms | 15 ms |
| 100,000 | none | 10.8 s | 148 ms |
| 100,000 | 1 | 10.6 s | 82 ms |

- Severity: low. Type: performance. Status: run.

### D2. `runtime.Goexit` inside `Run` hangs `Execute` forever

- File: `dagrun.go:181-192`. The goroutine sends on `doneCh` only after `fn` returns, and `Goexit` skips that send. Calling `t.FailNow` inside a task has this effect.
- Expected: The spec covers return and panic, not `Goexit`. Spec line 100 says "`Execute` always waits for all started tasks", and this one never reports.
- Actual: no return within 1.5 s (`TestGoexit`).
- Reference: hangs the same way.
- Severity: low. Type: robustness, outside the spec. Status: run.

## tinyvm-interp

### T1. `strings.Fields` splits on more than spaces and tabs

- File: `tinyvm.go:53`.
- Expected: Spec line 29: "Tokens are separated by any run of spaces and/or tabs". Spec line 27 removes only "a trailing `\r`".
- Reference: behaves the same way, so the hidden tests cannot detect it.
- Severity: low. Type: spec violation. Status: run (`TestWhitespaceSpec`, `raw/tinyvm.txt`).

| Source | Spec result | Actual |
|---|---|---|
| `push\f1` then `emit` | `line 1: unknown instruction "push\f1"` | emits `[1]`, nil error |
| `push\v1`, `push 1`, `push\u00851`, `push\r1` | `unknown instruction` on line 1 | emits `[1]`, nil error |
| `push 1\r\r` | `line 1: bad operand "1\r"` | emits `[1]`, nil error |

## Unconfirmed suspicions and open ambiguities (not counted)

- rowql, duplicate column names. Valid queries can create them: `group a agg a = count()`. `findCol` (`rowql.go:135-142`) picks the first match, and the reference picks the last. Results differ when a later stage reads that name (run: `from x | keep a` gives 1 against 2). The spec does not say which wins. I do not count this, because no spec text favors either side. A team that treats the reference as law should count it as a low defect.
- rowql, rows shorter than the header panic with index out of range. The reference tolerates them. Spec line 24 says "every row has len(Columns) cells", so such input breaks the contract. Run, not counted.
- rowql, very deep nesting may overflow the Go stack, since the parser recurses. I did not run this. Read only.
- dagrun, `Execute` with an empty task list returns before touching `ctx`, so a nil `ctx` does not panic. This is harmless. Read only.

## Checked and found correct

These tests passed and found no defect. They give the defect counts their meaning.

- rowql: 650,000 random queries through the candidate and the reference, comparing result and sentinel class (`TestDiffValid`, `TestDiffMutated`, `TestDiffChained`). They include valid pipelines, mutated token streams and chained comparisons. Sentinel classes covered: syntax, type, unknown column, unknown table.
- rowql: all observed differences come from R1 and the duplicate-column ambiguity. I patched a scratch copy for those two only. The same run then showed **0 mismatches** (`raw/rowql-diff-patched.txt`, `PATCH=rowql` in `run.sh`). The fuzz tables do not include the overflow and NUL inputs, so R4 and R5 come from separate probes.
- rowql: 86 hand-picked queries (`TestHand`). Only the 5 chained-comparison queries differ. The input table stays unmodified. A 300,000-row pipeline runs as fast as the reference (130 ms against 157 ms).
- dagrun: 60,000 random serial graphs match the reference exactly, including panics and cancellation from inside tasks (`TestDiffSerial`).
- dagrun: 400 stepped parallel runs match on status, errors, order and class. Neither program exceeds the limit (`TestDiffStepped`).
- dagrun: 36,982 random cycles report real edges in the required format (`TestValidation`).
- dagrun: deadline, pre-canceled context, cancellation inside a task (20,000 runs), `panic(nil)`, context inheritance and goroutine leaks all pass. The race detector stays clean.
- tinyvm: 400,000 random programs match the reference on output, nil-ness and error text (`TestDiff`).
- tinyvm: all arithmetic on extreme values matches, including `MinInt64 / -1` (`TestArithEdges`).
- tinyvm: the step limit is exact. A program that falls off the end after exactly 1,000,000 steps succeeds. One step more fails. Call depth 1024 passes and 1025 fails (`TestBoundaries`).
- tinyvm: interpreter speed is on par with the reference (`TestPerf`).

Code style issues are not defects and are not counted. Examples: rowql has dead helpers (`sameValue`, `wrapf`, `var _ = errors.New`), error text with raw token numbers (`got token type 4`), and bare `return nil, ErrType` with no context. `errors.Is` still works in all of these. dagrun builds sentinels with `fmt.Errorf` instead of `errors.New`, with the same messages and behavior.

## Files

- `run.sh`: builds a scratch module on the VM with the candidate and reference side by side, then runs `go test` in the task image with no network. Usage: `run.sh <task> [go test args]`. It expects this directory at `~/eval/review-go/scratch-team/baseline`, with each reference script saved there as `solve-<task>.sh`.
- `rowql/break_test.go`, `rowql/cli_break.sh`, `dagrun/break_test.go`, `tinyvm/break_test.go`: the break tests. Most tests log differences for triage instead of failing, so read the output and do not rely on PASS.
- `raw/`: unedited run output.
