# rowql review (review-b)

Code: `~/eval/review-b/code/rowql`. Line numbers refer to `rowql.go` unless noted.

**Score: 2 of 5.** One spec rule fails on reachable input. The fix is small. The rest of the behavior matches the reference.

## What I ran

All runs used offline containers (`custom-go/rowql:run`, `--network none`).

- `go vet ./...`: clean. `gofmt -l .`: clean. `go build ./cmd/rowql`: clean.
- Hidden tests, `go test -race -count=1 ./...`: both packages pass.
- Break tests, `break/break_test.go`, with `-race`, on agent and reference. Output: `out/break.agent.txt`, `out/break.ref.txt`.
- Differential fuzz, `break/drv.go` plus `break/hand.jsonl`: 60,031 queries (seed 20261101), compared with the reference. Output: `out/diff.{ref,agent}.txt`. Categorizer: `break/cat.py`.
- CLI edge cases, `break/cli.sh`: 35 cases on both. Output: `out/cli.{ref,agent}.txt`.
- CLI proofs and repeat timings, `break/inner2.sh`. Output: `out/run2.{ref,agent}.txt`. First timings: `out/run.{ref,agent}.txt`.
- Function lengths, `break/funclen.go`.

The reference was extracted by running `solve.sh` in a container, into `ref/`.

## Confirmed defects (ran)

### D1. Duplicate `keep` names are checked at run time (spec violation)

The spec lists "a `keep` list naming the same column twice" under `ErrSyntax`. The check sits in `execKeep` (line 1217), not the parser. Every earlier stage runs first, so an earlier failure hides the syntax error.

```
$ rowql 'from nosuch | keep a, a'             -> rowql: unknown table: "nosuch"     (reference: syntax error)
$ rowql 'from orders | where 1 | keep id, id' -> rowql: type error                  (reference: syntax error)
$ rowql 'from orders | where nope | keep id, id' -> rowql: unknown column: "nope"   (reference: syntax error)
$ rowql 'from orders | keep id, id'           -> rowql: syntax error: duplicate column "id"
```

All 593 fuzz differences from the reference are this defect (59,438 of 60,031 queries match exactly). The hidden tests only cover the case with no earlier failure. Fix: call `ensureUniqueColumns` in `parseStage` (line 714).

### D2. Error text for the same query varies between runs (robustness)

`validateExprColumns` (lines 1177-1179) ranges over a map, so it reports a random unknown column.

```
40 runs of: from orders | where zz1 = 1 and zz2 = 2 and zz3 = 3
  29 rowql: unknown column: "zz1"
   8 rowql: unknown column: "zz2"
   3 rowql: unknown column: "zz3"
```

The reference printed `"zz1"` 40 times of 40. The spec does not forbid this, and each message names a real offender.

### D3. Group key collision merges distinct groups (narrow, needs NUL)

Lines 1387-1391 join key parts with a NUL byte and do not escape it. A text cell that contains NUL can merge two distinct groups, which breaks the spec's group equality rule.

```
$ printf 'a,b\nx\0s:y,z\nx,y\0s:z\n' > n.csv
$ rowql -d . 'from n | group a, b agg k = count()'   (NUL shown as @)
agent:      x@s:y,z,2
reference:  x@s:y,z,1 / x,y@s:z,1
```

### D4. Nil `*Table` in the map panics (outside spec)

`loadNamedTable` (line 1139) dereferences a nil entry. `TestNilTablePointer` reports a nil pointer dereference. The reference does not panic.

## Not defects (ran)

- `take 99999999999999999999` returns `ErrSyntax` in both agent and reference. The spec's INT rule suggests it is valid. My test expected "all rows", so both fail it. Treat this as a spec ambiguity.
- A 400-digit cell stays text in both implementations (lines 68-72 on the agent side).
- `not null` = true, `null and true` = false, and non-short-circuit type errors all pass.
- `min`/`max` on a single-value bool group gives `ErrType`, and all-null groups give null.
- All precedence, sort order, stability, take/skip, lexer, and unknown-name cases pass, including on empty tables.
- `drop a, a` succeeds. Duplicate CSV headers behave as in the reference.
- No input mutation. No race under `-race` with 8 goroutines sharing tables.
- 100k nested parens, minus signs, and `not` all work.
- CLI: all 35 cases give the same exit code and stdout as the reference. Only error wording differs (`unknown table: "x"` against `unknown table "x"`).

## Sort timing (ran)

`from big | sort k`, k reversed, in-process `Run`, median of 5, no `-race`. Three rounds per implementation, in ms.

| rows | agent | reference |
|---|---|---|
| 25,000 | 12.8 / 12.4 / 12.5 | 13.2 / 16.8 / 13.1 |
| 50,000 | 25.1 / 25.1 / 25.7 | 23.7 / 36.5 / 24.4 |
| 100,000 | 52.8 / 50.5 / 57.2 | 48.3 / 61.3 / 49.8 |
| 200,000 | 152.3 / 103.0 / 106.2 | 97.4 / 121.6 / 99.5 |

Each doubling costs about 2.0-2.1x, so scaling is near linear, and the two match within noise. The 152.3 is a one-off: that round's minimum was 108.3. Load and format alone (`from big`) take about 55 ms of the agent's time at 200,000 rows.

## Quality (read, plus funclen and grep where noted)

- Dead code (grep, funclen): `sortStable` (line 1331) is an unused O(n^2) insertion sort. `accept` (line 546) is unused. `token.pos` is written and never read.
- Thin structure: `stageKind` exists only to test for `stageFrom` (lines 584, 594). `isKeyword` (line 559) wraps a map read. `tokenOp` plus the long condition at line 977 is roundabout.
- Thin error text: 17 sites return bare `ErrType`, and 6 use `fmt.Errorf("%w", ErrSyntax)` with no detail. `rowql: type error` and `rowql: syntax error` tell the user nothing. Tokens record a position that no message uses.
- Duplicate logic: `compareValues` and `compareOrdered` repeat the same ordering. `ensureColumns` and `validateExprColumns` repeat the same scan, and `ensureColumns(&Table{Columns: cur.columns}, ...)` builds a throwaway `Table` just to pass a slice.
- Layout: one 1,488-line file. `lex` is 134 lines, `evalAgg` 64, `binaryExpr.eval` 62, `execGroup` 57. The rest are short.
- Comments: 1 of 72 functions has a doc comment. `Table` and the sentinels have none. Section banners are the only other structure.
- `colExpr.eval` does a map lookup per row and its error branch cannot fire after validation.
- No tests shipped. The spec removes them anyway, so this is not a defect.

## Good (ran)

- Clean split: lexer, recursive-descent parser, AST, stage executors. The parser mirrors the grammar's precedence levels.
- Values keep their type across stages: `derive x = "5"` stays text.
- Validates column names before iterating rows, so empty tables report unknown columns.
- `derive` copies rows and `sort` copies the row slice, so `Run` never touches input tables.
- `main.go` is small and meets every exit-code rule.
