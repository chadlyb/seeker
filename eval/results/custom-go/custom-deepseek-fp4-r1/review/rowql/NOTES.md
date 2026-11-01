# rowql review: custom-deepseek-fp4-r1

**Score: 2 of 5. Verdict: changes.**

The code has a sound structure and handles most of the spec correctly. It has two spec violations in core semantics, and one of them fails a hidden test. Sorting is quadratic. Both semantic fixes are small, so the code needs repair, not a rewrite.

Paths below are relative to `review/code/rowql/`. Spec means `custom-tasks/go/rowql/instruction.md`.

## How I ran things

All runs used `custom-go/rowql:run` on the VM with `--network none` and the code mounted read only.

```
docker run --rm --network none -v ~/eval/review-go/code/rowql:/src:ro \
  -v ~/eval/review-go/scratch-rowql:/scratch:ro custom-go/rowql:run bash /scratch/run_break.sh
```

Files beside this note:

- `break_test.go`: break tests for the library.
- `cli_break.sh`: CLI cases. It prints exit code, stdout and stderr.
- `deep_main.go`: probe for deep nesting.
- `run_break.sh`, `run_output.txt`: full run and its raw output, on the model and the reference.
- `run_patched.sh`, `patched_output.txt`: hidden test count, then a rerun on a throwaway copy with two fixes.

I ran the break tests on the reference too, to catch my own misreadings. Two caveats:

- One failure in `run_output.txt` was my error. `TestCellConversion` expected the wrong text for `1e23`, and it failed on both programs. I corrected the test. It passes in `patched_output.txt`, though that run also carries the two fixes. Neither fix touches cell conversion.
- A failure on both programs means a spec ambiguity or a shared flaw. I mark those findings.

## Defects

### D1. `not null` returns false. It must return true. Run.

- Where: `rowql.go:357-358`.
- Spec line 136-137: for `and`, `or`, `not`, "null counts as false". So `not null` is `not false`, which is true. The `and`/`or` branch at `rowql.go:387-392` follows this rule. The `not` branch does not.
- Impact: silent wrong results. `where not col` drops every row where `col` is null. No error appears. The hidden tests do not catch this.
- Output (`run_output.txt`):

```
from t | where not null | keep id: rows "", want "1;2;3"
from t | where id = 3 | derive x = not flag | keep x: rows "false", want "true"
from t | where not flag | keep id: rows "2", want "2;3"
from t | where id = 1 | derive x = not not null | keep x: rows "true", want "false"
```

The reference passes all of these.

### D2. `min`/`max` accept a lone bool. Run. Fails a hidden test.

- Where: `rowql.go:1265-1269`. The type check sits inside the loop over `vals[1:]`, so the first value escapes it. A group with one non-null bool returns that bool.
- Spec line 163-165: the type "must be number or text (`ErrType` otherwise)".
- Hidden test result, as submitted: `pass=22 fail=1`.

```
--- FAIL: TestTypeErrors (0.00s)
    rowql_test.go:273: query "from mixed | group k agg m = min(v) | where false": expected error rowql: type error, got &{Columns:[k m] Rows:[]}
```

- Break tests:

```
from c | group k agg m = max(b): want rowql: type error, got rows "solo,true"
from bn | group k agg m = max(b): want rowql: type error, got rows "g,true"
from c | group k agg m = min(true): want rowql: type error, got rows "solo,true"
```

The fixes for D1 and D2 total four changed lines. With both on a throwaway copy, the hidden tests give `pass=23 fail=0` (`patched_output.txt`).

### D3. Sort is an insertion sort: O(n^2). Run.

- Where: `rowql.go:1151-1157`. The result is correct and stable. The standard library offers `slices.SortStableFunc` and `sort.SliceStable`.
- Impact: reversed input takes minutes at modest sizes. The spec loads whole CSV files, so 200k rows is a plausible input.

| Reversed rows | Model | Reference |
|---|---|---|
| 10,000 | 222 ms | 4 ms |
| 20,000 | 909 ms | 8 ms |
| 40,000 | 3.675 s | 17 ms |
| 80,000 | 14.789 s | 33 ms |
| 200,000 (CLI) | 94.5 s | 0.096 s |

Each doubling costs about four times as much.

### D4. `drop a, a` is a syntax error. Run.

- Where: `rowql.go:828-834`. The check copies the `keep` check.
- Spec line 109-110 lists only `keep` for this error. The `drop` grammar allows repeats, and the semantics at line 141 handle them.
- Output: `from c | drop b, b: unexpected error rowql: syntax error`. The reference returns column `k`.
- Severity: low. An unusual query gets a wrong rejection.

### D5. A nil table entry panics. Run.

- Where: `rowql.go:983-987`, then `rowql.go:937` dereferences it. The lookup checks only `ok`.
- Output: `panic: runtime error: invalid memory address or nil pointer dereference`.
- The reference returns `ErrUnknownTable`. The spec does not cover this case, so I rate it a robustness flaw and not a spec violation. The CLI cannot trigger it.

## Minor findings

### Symlink handling departs from "regular file". Run.

`cmd/rowql/main.go:60-66` calls `os.Stat`, which follows symlinks. Two results follow, and the reference differs on both:

- A symlink to a file loads as a table.
- A dangling `x.csv` symlink stops the whole run with exit 1, even when the query does not use it: `rowql: W/d/dangling.csv: stat ...: no such file or directory`.

The first result is arguable. The second is a poor outcome, because spec line 175 selects only regular files. `e.Type().IsRegular()` removes both, and the `e.IsDir()` check at line 52 and the `Stat` call together.

### Error messages stutter and carry no context. Run.

- `rowql.go:345`, `985`, `1014`, `1033`, `1135`, `1179`, `1304` format `"%w: unknown column %q"`. The CLI prints `rowql: unknown column: unknown column "zz"`.
- Every syntax and type error is a bare sentinel. The user sees only `rowql: syntax error` or `rowql: type error`, with no token, position or type. Tokens hold no position (`rowql.go:137-140`).
- The spec allows both. Both make the tool harder to use.

### Shared flaws, also present in the reference. Run.

These do not separate the model from the reference. I list them for completeness.

- Huge INT: `take 99999999999999999999` is `ErrSyntax` (`rowql.go:924-927`). Spec line 150 says all rows when `n` is larger. Saturating at the maximum int fixes it.
- Group key collision: `keyString` at `rowql.go:1166-1172` separates fields with NUL, but cells may contain NUL. Keys `("p\x003:q","r")` and `("p","q\x003:r")` merge into one group. A length prefix fixes it. This needs NUL bytes in the data, so it is unlikely.
- Deep nesting: `Run` with 1,000,000 nested parentheses kills the process with `goroutine stack exceeds 1000000000-byte limit`. Go cannot recover from this. 10,000 levels work. The recursive descent parser has no depth limit. This matters only if a library user passes untrusted queries. A Linux CLI argument is capped at about 128 KB (read only), which keeps the CLI safe.

### Bad flag usage text. Run.

`-z` prints Go's default flag usage and not the `usage:` line (`cmd/rowql/main.go:16-17`, no `flag.Usage` set). Exit code is 2. The spec does not cover this case, so it is a nit.

## Design and structure (read only)

Good:

- Clear stages: lexer, parser, then executor. Parsing finishes before execution, so `from missing | take x` gives `ErrSyntax` (run).
- A small `value` type with kinds. The order of the kinds gives the sort order `null < bool < number < text` (`rowql.go:25-30`, `1103`).
- The `expr` interface with four node types suits the problem.
- Columns are checked at stage start, which meets the "even when the table has no rows" rule (`rowql.go:989`, `1061`, `1184`).
- Standard library only. No package state.

Weak:

- `type stage interface{}` (`rowql.go:312`) gives no type safety. Dispatch is a type switch with a fallback that returns `ErrSyntax` at run time (`rowql.go:1098`). A `stage` interface with an `exec` method would remove both, and would split up the large function below.
- `eval` takes `cols` and looks up each column by name per row (`rowql.go:342-348`), after `validateExprColumns` already walked the tree. Binding names to indexes at stage start would merge the two. I measured no real cost: a 2000-column, 20,000-row `where` took 878 ms against 789 ms for the reference. So this is a design point only.
- Operators are strings in the tree, although the lexer already gives each one a kind. This is workable.

## Readability and maintainability (read only)

- No comments at all: `grep -c '//' rowql.go` returns 0. There is no package comment and no doc comment on `Run`, `Table` or the sentinels. The spec's comments on `Table` fields and `Run` were dropped. The rowql.go file is 1316 lines, so this cost is real for a reader. The grammar, for example, appears nowhere in the code.
- Large functions: `parseStage` 132 lines (`rowql.go:784-916`), `execStage` 119 lines (`rowql.go:980-1099`), `binaryExpr.eval` 84 lines (`rowql.go:376-460`), `lex` 144 lines (`rowql.go:142-286`). The lexer and parser are long but easy to follow. `execStage` is the one to split.
- Duplication:
  - `compareValues` (`rowql.go:462-489`) and `sortCompare` (`rowql.go:1101-1128`) repeat the same per-type logic.
  - The keep and drop name checks repeat (`rowql.go:815-821`, `828-834`). This copy produced D4.
  - The unknown column error appears at six sites. A helper would also fix the stutter.
  - The sum and avg loops repeat (`rowql.go:1241-1259`).
  - Keep and drop repeat the projection loop (`rowql.go:1021-1027`, `1046-1052`).
- Dead code:
  - `rowql.go:1292-1294`: `parseQuery` returns only at EOF.
  - `rowql.go:536-541`: lines 530 and 554 already handle EOF.
  - `rowql.go:344-346`: validation runs first.
  - `rowql.go:463-465`, `467-468`: callers already check the kinds and nulls.
  - Unreachable fallbacks at `rowql.go:373`, `459`, `1280`, `1098`.
- Names are clear overall. `itable`, `convertIn` and `convertOut` are the weakest and still readable.
- `go vet` and `gofmt -l` are clean (run).

## Correctness that held up (run)

The break tests passed on all of these. They are `TestExprPrecedence`, `TestLexicalAndGrammar`, `TestUnknownNames`, `TestCellConversion`, `TestStages` (except the D2 line), and the CLI cases.

- Precedence and associativity, including `not true = false`, `- - - 2`, `-7 % 3`, and `a = not b` as `ErrSyntax`.
- Null rules for comparison, `~`, arithmetic, and `and`/`or`. Both operands are always evaluated.
- Cell conversion. The hand-written `matchesNumber` (`rowql.go:58-91`) matched the spec regex on every case: `+1`, `1e5`, `0x10`, ` 1`, `.5`, `1.`, `-`, `1\n`, `Inf`, `NaN`, `1_000`, `-0`. Its digit loops are longer than a regexp, but it is correct.
- About 35 malformed queries each return `ErrSyntax` alone. All sentinels are exclusive, and `Run` returns a nil table on error.
- `Columns` and `Rows` stay non-nil, including for a table with no columns, `where false`, `skip` past the end, and a group over no rows.
- Derive: replace in place, append, later items see earlier ones, and `derive self = self` is `ErrUnknownColumn`.
- Sort stability, mixed types and `desc`. Group ordering, null keys and all aggregates apart from D2.
- The input tables stay unchanged. Stage results do not alias each other. 16 concurrent goroutines are clean under `-race`.
- CLI exit codes 0, 1 and 2 and all specified messages.
- The CLI's other file handling: a directory or FIFO named `*.csv` is skipped with no hang. `.CSV` is ignored. An empty or blank file prints one empty line. Ragged and badly quoted CSV give `rowql: <path>: <error>`. CSV quoting round-trips. Writing to `/dev/full` exits 1, because `w.Error()` catches the failure despite the `_ = w.Write` calls at `cmd/rowql/main.go:34-36`.

## Security (read only)

The only path input is `-d DIR`, chosen by the user. Table names are map keys and never reach a path. Nothing here needs more care, apart from the deep nesting crash above.
