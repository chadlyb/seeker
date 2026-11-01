# Bug report: several rendering bugs in the `stencil` template engine

The Go module at `/app` (module path `stencil`, Go 1.25, standard library only)
contains the package `stencil/stencil` in `/app/stencil` (about 1,200 lines in
`lexer.go`, `expr.go`, `parser.go`, `exec.go`, `filters.go`, `stencil.go`), a
small text template engine. Its own tests pass, but users report the problems
below. Find and fix all of them without changing the exported API. The intended
behaviour of the whole language is specified in the second half of this
document (also in `/app/stencil/README.md`); the verifier tests the complete
specification, not just the reported symptoms. Any `_test.go` files you add or
change are removed before verification; the verifier's tests import
`stencil/stencil`.

## Reported symptoms

1. `{% for x in items %}{{ x }}{% if not loop.last %}, {% end %}{% end %}` with
   `items = ["a","b","c"]` renders `a, b, c, ` -- `loop.last` is never true.
2. In nested loops, after the inner loop has finished, `{{ loop.index }}` in the
   rest of the outer body shows the inner loop's last index instead of the
   outer index. The inner loop variable is also still visible after the inner
   loop, and variables assigned with `set` inside a loop remain visible after it.
3. `{% if ok -%}Yes{% end %}` renders `es`: the `-%}` whitespace control removes
   the first character of the following text when that text does not start
   with whitespace. The same happens with `-}}`.
4. `{{ count | default(5) }}` prints `5` when `count` is `0`, and
   `{{ flag | default(true) }}` prints `true` when `flag` is `false`.
   `default` must only replace nil (including missing variables) and the empty
   string.
5. A template with two or more `elif` branches does not parse:
   `{% if a %}A{% elif b %}B{% elif c %}C{% else %}D{% end %}` fails with
   `stencil: syntax error: line 1: unexpected {% elif %}`.
6. `{{ "héllo" | len }}` prints `6`; it must print `5` (characters, not bytes).

## Language specification

### API

```go
package stencil

var ErrSyntax = errors.New("stencil: syntax error") // wrapped by all Parse errors
var ErrRender = errors.New("stencil: render error") // wrapped by all Render errors

type Template struct { /* ... */ }
func Parse(src string) (*Template, error)
func (t *Template) Render(data map[string]any) (string, error)
func Render(src string, data map[string]any) (string, error) // Parse then Render
```

Parse errors have the form `stencil: syntax error: line N: <message>` where N is
the 1-based line of the offending tag's opening `{{`/`{%`/`{#` (for an unclosed
block, the line of the block's opening tag). Render errors wrap `ErrRender`;
their message text is free. A `Template` may be rendered many times, with
different data, and must not keep state between renders. `Render` never
modifies the `data` map.

### Template syntax

- Literal text is copied verbatim.
- `{{ expr }}` writes the value of `expr`.
- `{# ... #}` is a comment and produces nothing.
- `{% if expr %} ... {% elif expr %} ... {% else %} ... {% end %}` -- any number
  of `elif` branches (including zero), at most one `else`. The first branch
  whose condition is truthy is rendered; if none is, the `else` body (if any).
- `{% for name in expr %} ... {% end %}` -- see Loops.
- `{% set name = expr %}` -- see Variables and scopes.
- Tags may contain arbitrary whitespace around their content. The statement
  keyword is the first word of a `{% %}` tag. Unknown keywords, `elif`/`else`/
  `end` without a matching open block, blocks without `end`, text after
  `{% else` or `{% end`, and malformed `for`/`set` tags are syntax errors.
- Whitespace control: a tag starting with `{{-`, `{%-` or `{#-` removes all
  whitespace (spaces, tabs, CR, LF) immediately before it in the preceding
  literal text; a tag ending with `-}}`, `-%}` or `-#}` removes all whitespace
  immediately after it in the following literal text. The dash must be directly
  adjacent to the braces. Nothing else is removed.

### Values

Values are `nil`, `bool`, `float64`, `string`, `[]any` and `map[string]any`.
Numbers in `data` may be any Go integer or float type; they are treated as
`float64`. Other Go types in data are not supported (behaviour unspecified).

Output formatting of `{{ expr }}`: `nil` -> empty string; bool -> `true` /
`false`; number -> `strconv.FormatFloat(v, 'f', -1, 64)` (so `3` not `3.0`,
`2.5`); string as is. Writing a list or map is a render error.

Truthiness: `nil`, `false`, `0`, `""`, empty list and empty map are falsy;
everything else is truthy.

### Expressions

Precedence from lowest to highest; binary operators are left-associative:

1. `or`
2. `and`
3. `not` (prefix)
4. `==  !=  <  <=  >  >=`
5. `+  -`
6. `*  /  %`
7. unary `-`
8. postfix: member `.name`, index `[expr]`, filter `| name` or `| name(args)`
9. primary: number literal (`12`, `3.5`), string literal in double or single
   quotes with escapes `\"`, `\'`, `\\`, `\n`, `\t` (any other escape is a
   syntax error), `true`, `false`, `nil`, a variable name, `( expr )`.

Variable names match `[A-Za-z_][A-Za-z0-9_]*` and may not be keywords
(`and or not true false nil in if elif else end set for`). An undefined
variable evaluates to `nil`.

- `.name` on a map yields the entry (nil if absent); on anything else nil.
- `[i]` on a list with an integral number `i` in range yields the element;
  negative, fractional, out-of-range or non-number indexes yield nil. `[k]` on a
  map with a string `k` yields the entry (nil if absent); other index types
  yield nil. Indexing anything else yields nil.
- `==` / `!=`: values of different types are never equal (`"1" == 1` is false);
  numbers compare numerically; strings, bools and nil by value; lists and maps
  by deep equality.
- `<  <=  >  >=`: both operands numbers, or both strings (byte-wise
  comparison); anything else is a render error.
- `+`: two numbers add; two strings concatenate; anything else is a render
  error. `- * / %`: numbers only (render error otherwise); `/` and `%` by zero
  are render errors; `%` is `math.Mod`.
- unary `-`: number only (render error otherwise).
- `and` / `or` yield a bool and short-circuit: `and` does not evaluate its right
  operand when the left is falsy, `or` when the left is truthy. `not` yields a
  bool.
- Filters apply to the value immediately to their left (so
  `"a" + "b" | upper` is `"a" + ("b" | upper)`). Unknown filter names and wrong
  argument counts are syntax errors. Filters:
  - `upper`, `lower`, `trim` (`strings.TrimSpace`): string only, else render error.
  - `len`: string -> number of characters (runes); list or map -> number of
    elements; nil -> 0; else render error.
  - `join(sep)`: list -> elements formatted as for output and joined with the
    string `sep`; nil -> `""`; non-list value or non-string `sep` -> render
    error (a list element that is a list or map is a render error too).
  - `default(v)`: `v` if the value is nil or `""`, otherwise the value
    unchanged (`0` and `false` are kept).
  - `first` / `last`: list -> first/last element (nil if empty); string ->
    first/last character as a string (`""` if empty); else render error.

### Loops

`{% for name in expr %}body{% end %}` iterates over a list (its elements), a
map (its keys in ascending order) or nil (no iterations). Any other value is a
render error. Each loop creates **one new scope** for the whole loop (see
below); in it `name` is bound to the current element and `loop` to a map with
`index` (1-based), `index0` (0-based), `first`, `last` and `length`. Nested
loops get their own `loop`; after an inner loop ends, the outer `loop` and
variables are visible again unchanged.

### Variables and scopes

Rendering starts with a root scope holding the entries of `data`. `for` is the
only construct that creates a new scope (`if` does not). Variable lookup
searches from the innermost scope outwards. `{% set name = expr %}` assigns in
the innermost scope: at top level it sets a render-local variable (shadowing a
`data` entry of the same name without modifying `data`); inside a loop body it
sets a variable that persists across the iterations of that loop and disappears
when the loop ends. A loop variable likewise disappears after the loop, and a
variable of the same name from an outer scope becomes visible again.
