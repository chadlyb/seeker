# tinyvm: a small stack-machine assembler and interpreter

Implement a Go package that assembles and runs programs for the stack machine
specified below.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `tinyvm`, Go 1.25).
  Standard library only; do not change the module path.
- Put your code in package `tinyvm` in the module root.
- Any `_test.go` files you write are removed before verification; the verifier's
  tests import the package as `tinyvm`.

Exported API (exactly):

```go
const MaxSteps = 1_000_000
const MaxCallDepth = 1024

// Run assembles src and executes it with the given input stream.
// It returns the values emitted by the program.
func Run(src string, input []int64) (output []int64, err error)
```

## Source format

- The source is split into lines on `\n`; a trailing `\r` on a line is removed.
  Everything from the first `;` on a line to the end of the line is a comment.
  Tokens are separated by any run of spaces and/or tabs. Lines with no tokens
  (after comment removal) are ignored.
- **Label line:** a line whose first token ends in `:`. The label name is that
  token without the colon and must match `[A-Za-z_][A-Za-z0-9_]*`; the token
  must be the only token on the line. A label refers to the next instruction
  that follows it in the source (several labels may precede one instruction);
  a label after the last instruction refers to the end of the program (jumping
  there halts). Labels are case-sensitive and may be referenced before they are
  defined.
- **Instruction line:** a mnemonic (lowercase, exactly as listed) followed by
  zero or one operand token. No more than two tokens are allowed.

Line numbers in error messages are 1-based line numbers of the source text.

## Machine

The machine has a stack of `int64` values (the "top" is the last pushed value),
an input stream (the `input` slice, consumed front to back), an output list, a
program counter and a call stack of return addresses. Execution starts at the
first instruction. Arithmetic wraps around on overflow like Go `int64`.

Notation: `a b -> c` shows the stack before and after, top on the right.

| mnemonic | operand | effect |
|----------|---------|--------|
| `push N` | integer | pushes N. N must be accepted by `strconv.ParseInt(N, 10, 64)` (so an optional leading `+` or `-` is allowed). |
| `pop`    |         | `a ->` |
| `dup`    |         | `a -> a a` |
| `swap`   |         | `a b -> b a` |
| `over`   |         | `a b -> a b a` |
| `rot`    |         | `a b c -> b c a` |
| `pick N` | integer >= 0 | pushes a copy of the N-th element counted from the top (`pick 0` is the same as `dup`). N must be accepted by `strconv.ParseInt` and be >= 0. |
| `add` `sub` `mul` | | `a b -> a+b`, `a-b`, `a*b` |
| `div`    |         | `a b -> floor(a / b)`: rounds toward negative infinity. `-7 2 -> -4`, `7 -2 -> -4`, `-7 -2 -> 3`. |
| `mod`    |         | `a b -> a - b*floor(a/b)`: the result is zero or has the sign of `b`. `-7 2 -> 1`, `7 -2 -> -1`, `-7 -2 -> -1`, `7 2 -> 1`. |
| `neg`    |         | `a -> -a` |
| `cmp`    |         | `a b -> -1` if a < b, `0` if equal, `1` if a > b |
| `read`   |         | pushes the next input value |
| `emit`   |         | pops the top and appends it to the output |
| `jmp L`  | label   | jumps to L |
| `jz L`   | label   | pops a value; jumps to L if it is zero |
| `jnz L`  | label   | pops a value; jumps to L if it is non-zero |
| `call L` | label   | pushes the address of the next instruction on the call stack and jumps to L |
| `ret`    |         | pops a return address from the call stack and continues there |
| `halt`   |         | stops the program |

Running past the last instruction stops the program like `halt`. On normal
termination `Run` returns the output (never nil; an empty non-nil slice if
nothing was emitted) and a nil error.

## Errors

All error messages must be exactly as shown (`N` is the line number).

**Assembly errors** are detected before anything runs; `Run` then returns a nil
output. Lines are checked in order in a first pass; for one line the checks are
applied in the order listed, and the first failing check anywhere wins:

1. `tinyvm: line N: malformed line` -- a label line whose token is not alone on
   the line or whose name is invalid; or any line with more than two tokens.
2. `tinyvm: line N: unknown instruction "<token>"` -- first token is not a
   mnemonic from the table.
3. `tinyvm: line N: expected 1 operand` / `tinyvm: line N: expected no operands`
   -- wrong number of operands for the mnemonic.
4. `tinyvm: line N: bad operand "<token>"` -- `push`/`pick` operand is not a
   valid integer as defined above (including a negative `pick` operand).
5. `tinyvm: duplicate label "<name>" (lines A and B)` -- the second definition of
   a label, with A < B the two defining line numbers. This is detected in the
   first pass when the second definition is reached.

After the first pass completes without error, a second pass resolves jump
targets (`jmp`, `jz`, `jnz`, `call`) in program order; the first operand naming
no label fails with `tinyvm: line N: unknown label "<name>"`.

**Runtime errors** stop execution; `Run` returns the output emitted so far
together with the error:

- `tinyvm: line N: stack underflow` -- an instruction needs more values than the
  stack holds (`pop`, `dup`, `neg`, `emit`, `jz`, `jnz` need 1; `swap`, `over`,
  `add`, `sub`, `mul`, `div`, `mod`, `cmp` need 2; `rot` needs 3).
- `tinyvm: line N: pick out of range` -- `pick N` with N >= stack size (this is
  the error for `pick` on a too-small stack, not stack underflow).
- `tinyvm: line N: division by zero` -- `div` or `mod` with a zero divisor
  (checked after the underflow check).
- `tinyvm: line N: input exhausted` -- `read` with no input left.
- `tinyvm: line N: return with empty call stack`
- `tinyvm: line N: call depth exceeded` -- a `call` that would make the call
  stack deeper than `MaxCallDepth` (so 1024 nested calls are fine, the 1025th
  fails).
- `tinyvm: step limit exceeded` (no line number) -- at most `MaxSteps`
  instructions are executed; if the program has not stopped after exactly
  `MaxSteps` executed instructions, this error is returned. Every instruction
  executed, including jumps, counts as one step.

## Example

```
read            ; n
push 0          ; n acc
loop:
over            ; n acc n
jz done         ; n acc
swap            ; acc n
push 1
sub             ; acc n-1
swap            ; n-1 acc
read            ; n-1 acc x
add             ; n-1 acc'
jmp loop
done:
emit
halt
```

With input `[3, 10, 20, 30]` this emits `[60]`.
