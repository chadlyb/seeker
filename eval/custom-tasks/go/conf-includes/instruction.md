# Extend the `conf` parser: variable interpolation and file includes

The Go module at `/app` (module path `conf`, Go 1.25, standard library only)
contains the package `conf/conf` in `/app/conf`, which parses the "KVC"
configuration format via `Parse(r io.Reader) (map[string]string, error)`.
Extend it with **variable interpolation** and **`@include` directives** and add
`ParseFile`. Every existing behaviour described below must keep working: the
verifier runs regression tests for the old behaviour as well as tests for the
new features. Any `_test.go` files you add or change are removed before
verification; the verifier's tests import `conf/conf`. Feel free to restructure
the implementation (e.g. introduce a parser type), but keep the exported API.

## Existing behaviour (must be preserved)

Input is read line by line with `bufio.Scanner` semantics (lines end at `\n`,
a preceding `\r` is dropped). Each line is trimmed of leading/trailing
whitespace, then:

- empty lines and lines starting with `#` are ignored;
- `[name]` selects the current section. `name` must be a **valid name**: a
  non-empty run of ASCII letters, digits, `_`, `.` and `-`. Otherwise:
  `conf: line N: bad section header`. Keys that appear before any section
  header are stored unprefixed; keys in a section are stored as `section.key`;
- otherwise the line must contain `=`; the key is the trimmed text before the
  first `=` and must be a valid name. Errors: `conf: line N: expected key = value`
  (no `=`), `conf: line N: bad key`;
- the value is the trimmed text after the first `=`. If it starts with `"` it is
  a quoted value: the text up to the closing `"`, with escapes `\"`, `\\`, `\n`,
  `\t` (any other `\x` is `conf: line N: bad escape`, including a trailing `\`).
  Anything other than whitespace after the closing quote is
  `conf: line N: trailing characters after quoted value`; a missing closing quote
  is `conf: line N: unterminated quoted value`. An unquoted value is taken
  literally to the end of the line (it may contain `#`, `"` or `=`); an empty
  value is allowed;
- a key assigned twice keeps the last value;
- `N` is the 1-based line number; `Parse` returns `nil, err` on the first error.

## New: variable interpolation (applies to `Parse` and `ParseFile`)

After a value has been decoded (escape processing for quoted values happens
first), `$` sequences in it are expanded:

- `$$` produces a literal `$`;
- `${name}` is replaced by the value of a key assigned **earlier** (in this
  file, an including file, or a previously included file). `name` must be a
  valid name, otherwise `conf: line N: bad variable reference`. Lookup: if the
  current section is non-empty, `section.name` is tried first, then `name`. If
  neither exists: `conf: line N: undefined variable "name"` (the name as
  written). Replacement is a single pass: `$` characters in the substituted
  value are not expanded again;
- a `${` without a closing `}` on the line: `conf: line N: unterminated variable reference`;
- any other `$` (not followed by `$` or `{`) is kept literally.

Example:

```
root = /srv
[app]
dir = ${root}/app      # app.dir = /srv/app
log = ${dir}/log       # app.log = /srv/app/log  (app.dir found first)
price = $$5            # app.price = $5
```

## New: directives and `ParseFile`

```go
// ParseFile parses the file at path, following @include directives.
func ParseFile(path string) (map[string]string, error)
```

A trimmed line starting with `@` is a directive. The directive name is its first
whitespace-delimited token.

- `@include <path>`: the argument is the rest of the line trimmed; if it starts
  with `"` it is decoded like a quoted value. The included file is parsed at
  that point, writing into the same result map (later assignments win, and
  variables defined before the include are visible inside it and vice versa).
  The included file starts with **no current section**; after it finishes, the
  including file continues in the section it was in. A relative path is
  resolved relative to the **directory of the including file**
  (`filepath.Join(filepath.Dir(includingPath), arg)`); an absolute path is used
  as is.
- `@include` with an empty argument: `conf: line N: bad include`.
- Any other directive: `conf: line N: unknown directive "@name"`.
- `@include` inside `Parse(r)` (no file context): `conf: line N: include not allowed here`
  (after the empty-argument check).

Error messages from `ParseFile` carry the file path: `conf: <path>: line N: <msg>`
where `<path>` is the string passed to `ParseFile` for the top-level file, and
the resolved path as described above (the result of `filepath.Join` or the
absolute path) for included files. The `<msg>` parts are exactly those listed in
this document. In addition:

- a file that `os.Open` fails to open as an include:
  `conf: <includingPath>: line N: include failed: <os error text>`; the returned
  error must wrap the `os.Open` error so that `errors.Is(err, fs.ErrNotExist)`
  works for a missing file;
- if `ParseFile`'s own path cannot be opened: `conf: <path>: <os error text>`,
  also wrapping the `os.Open` error;
- an include that refers to a file currently being parsed (the top-level file
  or any file in the chain of includes leading to this line) is an **include
  cycle**: `conf: <includingPath>: line N: include cycle`. Paths are compared
  after `filepath.Clean`.
