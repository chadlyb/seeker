# rowql: a pipeline query language over CSV tables

Implement `rowql`, a small query language that runs a pipeline of stages over
in-memory tables, plus a command-line tool that applies a query to the CSV
files in a directory.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `rowql`, Go 1.25).
  Standard library only; do not change the module path.
- Library: package `rowql` in the module root (`/app/*.go`).
- CLI: package `main` in `/app/cmd/rowql` (built with `go build ./cmd/rowql`).
- Sample tables are in `/app/data` (`orders.csv`, `customers.csv`).
- Any `_test.go` files you write are removed before verification. The verifier's
  tests import `rowql`, and build and run the CLI.

## Library API (exactly)

```go
package rowql

type Table struct {
	Columns []string   // header
	Rows    [][]string // every row has len(Columns) cells
}

var (
	ErrSyntax        = errors.New("rowql: syntax error")
	ErrType          = errors.New("rowql: type error")
	ErrUnknownColumn = errors.New("rowql: unknown column")
	ErrUnknownTable  = errors.New("rowql: unknown table")
)

// Run parses and executes query against the named tables.
func Run(query string, tables map[string]*Table) (*Table, error)
```

Every error returned by `Run` must satisfy `errors.Is(err, X)` for exactly the
sentinel `X` named in this document for that situation (wrap with `%w`).
Messages for unknown columns/tables must contain the offending name in double
quotes (`%q`). On error `Run` returns a nil table. On success the result's
`Columns` and `Rows` are non-nil (possibly empty) slices.

## Values and typing

Cells are strings; the engine works on typed **values**: `null`, `bool`,
`number` (float64) and `text`. A cell is converted when a table is loaded by
`from`:

- `""` -> null
- matches `^-?[0-9]+(\.[0-9]+)?$` -> number (via `strconv.ParseFloat`)
- `true` / `false` -> bool
- anything else -> text

Every output cell is formatted from its value: null -> `""`, bool -> `true` /
`false`, number -> `strconv.FormatFloat(v, 'f', -1, 64)` (so `1.50` becomes
`1.5`, `007` becomes `7`, `-3.0` becomes `-3`), text unchanged.

## Lexical structure

Whitespace (space, tab, CR, LF) separates tokens and is otherwise ignored.

- identifier: `[A-Za-z_][A-Za-z0-9_]*`. The following are **keywords** and may
  not be used as bare column/table names: `from where keep drop derive sort asc
  desc take skip group agg count sum avg min max and or not true false null`.
- bracket name: `[` followed by one or more characters other than `]`, then `]`.
  Names a column or table whose name is not an identifier or is a keyword
  (e.g. `[order date]`, `[from]`). Bracket names and identifiers are
  interchangeable wherever a name is expected.
- number literal: `[0-9]+(\.[0-9]+)?` (no sign; use unary `-`).
- string literal: `"` ... `"` with escapes `\"` and `\\` only; any other
  backslash sequence or an unterminated string is a syntax error.
- operators/punctuation: `| , ( ) = != < <= > >= + - * / % ~`.
- Anything else (e.g. `!` alone, `&`, `'`) is a syntax error.

## Grammar

```
query   := stage ( '|' stage )*
stage   := 'from' name
         | 'where' expr
         | 'keep' name ( ',' name )*
         | 'drop' name ( ',' name )*
         | 'derive' name '=' expr ( ',' name '=' expr )*
         | 'sort' name [ 'asc' | 'desc' ] ( ',' name [ 'asc' | 'desc' ] )*
         | 'take' INT
         | 'skip' INT
         | 'group' name ( ',' name )* 'agg' name '=' agg ( ',' name '=' agg )*
agg     := 'count' '(' ')' | 'count' '(' expr ')'
         | ( 'sum' | 'avg' | 'min' | 'max' ) '(' expr ')'
name    := identifier (non-keyword) | bracket name
INT     := number literal without a fractional part
```

Expression grammar, lowest to highest precedence (binary operators are
left-associative):

1. `or`
2. `and`
3. `not` (prefix)
4. comparison: `= != < <= > >= ~`
5. `+ -`
6. `* / %`
7. unary `-` (prefix, may be repeated)
8. primary: number literal, string literal, `true`, `false`, `null`, a column
   reference (identifier or bracket name), or `( expr )`.

Syntax rules (all `ErrSyntax`): empty query; first stage not `from`; `from`
appearing again later; unknown stage keyword; a `keep` list naming the same
column twice; `take`/`skip` with a non-integer or missing argument (note `-1`
is `-` followed by `1`, hence a syntax error); unknown aggregate function or
wrong number of arguments; any token sequence not matching the grammar;
trailing tokens after a stage that are not `|`.

## Semantics

Execution runs stages left to right over the current table (columns + rows of
values).

- `from T`: loads table `T` (`ErrUnknownTable` if missing).
- Column references in an expression are resolved against the current columns
  when the stage starts; an unknown column is `ErrUnknownColumn` **even when the
  table has no rows**. The same applies to names in `keep`, `drop`, `sort`,
  `group`.
- Operators:
  - `= != < <= > >=`: if either operand is null the result is `false`. Otherwise
    both operands must have the same type (`ErrType` if not): numbers compare
    numerically, texts byte-wise (`strings.Compare`), bools with
    `false < true`.
  - `~` ("contains"): if either operand is null -> `false`; both text -> `true`
    iff the right operand is a substring of the left; otherwise `ErrType`.
  - `+ - * / %`: if either operand is null -> null. Otherwise both must be
    numbers (`ErrType`). `/` and `%` with a zero divisor -> null. `%` is
    `math.Mod` (sign of the dividend).
  - unary `-`: null -> null; number -> negated; otherwise `ErrType`.
  - `and`, `or`, `not`: operands must be bool or null (`ErrType` otherwise); null
    counts as `false`. Both operands of `and`/`or` are always evaluated.
- `where e`: for each row `e` must evaluate to bool or null (`ErrType`
  otherwise); rows with `true` are kept, rows with `false`/null are dropped.
- `keep a, b`: the result has exactly the listed columns, in that order.
- `drop a, b`: removes the listed columns, keeping the order of the rest.
- `derive n = e, ...`: items are processed left to right; each evaluates `e` for
  every row. If `n` is an existing column its values are replaced in place
  (position unchanged); otherwise a new column `n` is appended. Later items in
  the same stage see earlier ones.
- `sort k1 [asc|desc], k2 ...`: stable sort by the keys in order (default
  `asc`). Values of different types order as `null < bool < number < text`;
  within a type as for comparisons. `desc` reverses the comparison for that key
  (so nulls come last).
- `take n`: keeps the first `n` rows (all rows if `n` is larger).
  `skip n`: drops the first `n` rows.
- `group g1, g2 agg n1 = a1, ...`: rows are grouped by the values of the group
  columns (two values are equal if they have the same type and the same
  formatted text). Groups are output in order of first appearance. Result
  columns: the group columns (in the listed order) followed by the aggregate
  names. Aggregates ignore null values of their argument:
  - `count()` = number of rows in the group; `count(e)` = rows where `e` is
    non-null;
  - `sum(e)` = sum of the non-null values, which must be numbers (`ErrType`);
    `0` if there are none;
  - `avg(e)` = mean of the non-null values (numbers, `ErrType` otherwise); null
    if there are none;
  - `min(e)` / `max(e)`: the smallest/largest non-null value; all non-null
    values in a group must be of the same type and that type must be number or
    text (`ErrType` otherwise); null if there are none.
  An aggregate expression that yields a type error for any row is `ErrType`.
- The result table's cells are the formatted values.

## Command-line tool

```
rowql [-d DIR] QUERY
```

- `-d DIR` (default `/app/data`): every regular file directly in `DIR` whose
  name ends in `.csv` is loaded with `encoding/csv` (default reader settings).
  The first record is the header; the table name is the file name without
  `.csv`. A file with no records becomes a table with no columns and no rows.
- `QUERY` is a single positional argument. If it is missing or there are extra
  positional arguments: print `usage: rowql [-d DIR] QUERY` to stderr, exit 2.
- On success, write the result as CSV to stdout with `encoding/csv`: the header
  row, then every data row (so an empty result prints just the header, and a
  table without columns prints a single empty line, which is what
  `csv.Writer.Write` produces for an empty record). Exit 0.
- If `Run` fails: print the error message followed by a newline to stderr
  (nothing to stdout), exit 1.
- If `DIR` cannot be read or a CSV file cannot be parsed: print
  `rowql: <path or dir>: <error>` to stderr, exit 1.

## Example

`rowql 'from orders | group customer agg n = count(), spent = sum(amount) | sort spent desc'`
on the sample data prints:

```
customer,n,spent
ada,3,220.5
cyd,1,200
dee,1,99
bob,2,95.25
```
