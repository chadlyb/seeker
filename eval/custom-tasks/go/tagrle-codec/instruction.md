# tagrle: a tiny run-length text codec

Implement a Go package that encodes arbitrary bytes into a printable ASCII string
and decodes such strings back to the original bytes.

## Where the code goes

- A Go module already exists at `/app` (`go.mod`, module path `tagrle`, Go 1.25).
  Use the standard library only; do not add dependencies or change the module path.
- Put your code in package `tagrle` in the module root (for example `/app/tagrle.go`).
- Any `_test.go` files you write are removed before verification; the verifier
  uses its own tests, which import the package as `tagrle`.

Exported API (exactly these names and signatures):

```go
func Encode(data []byte) string
func Decode(s string) ([]byte, error)

var ErrBadEscape  = errors.New("tagrle: bad escape")
var ErrBadRun     = errors.New("tagrle: bad run")
var ErrBadLiteral = errors.New("tagrle: bad literal")
```

## Encoding rules

Scan the input left to right, splitting it into maximal runs of identical bytes.

- A run of length `n >= 4` becomes a **run token** `~<n>:<HH>`: a tilde, the
  decimal count with no leading zeros, a colon, and the byte as two **uppercase**
  hex digits. The count is at most 999: a run longer than 999 emits one
  `~999:HH` token for every full 999 bytes, and the remainder `r` is then
  encoded by the normal rules (as a run token if `r >= 4`, as `r` single bytes
  if `1 <= r <= 3`, nothing if `r == 0`).
- A run of length 1 to 3 emits each byte separately:
  - a byte in the range 0x21..0x7E that is not `~` (0x7E) and not `%` (0x25) is
    emitted literally as itself;
  - any other byte (space, control characters, `~`, `%`, bytes >= 0x80) is
    emitted as an **escape token** `%HH` with two uppercase hex digits.
- `Encode(nil)` and `Encode([]byte{})` return `""`.

Examples:

| input                | output           |
|----------------------|------------------|
| `hello`              | `hello`          |
| `aaaa`               | `~4:61`          |
| `aaa`                | `aaa`            |
| `~~~~~`              | `~5:7E`          |
| `~~`                 | `%7E%7E`         |
| `a b`                | `a%20b`          |
| `aaaab~~~~  cc`      | `~4:61b~4:7E%20%20cc` |
| 1003 times `x`       | `~999:78~4:78`   |
| 1001 times `x`       | `~999:78xx`      |

## Decoding rules

`Decode` is the inverse. It scans the string from left to right:

- `%` must be followed by exactly two hex digits (upper or lower case are both
  accepted). Otherwise the error is `ErrBadEscape`.
- `~` must begin a token of the shape `~<count>:<HH>` where `<count>` is 1 to 3
  decimal digits with no leading zero and a value of at least 4, and `<HH>` is
  two hex digits (either case). Anything else (a count with a leading zero,
  a count below 4, four or more digits, a missing colon, missing or invalid hex
  digits, the string ending in the middle of the token) is `ErrBadRun`.
  In particular `~1000:41` must be rejected.
- Any other byte in the range 0x21..0x7E is a literal and decodes to itself.
- Any other byte (below 0x21 or above 0x7E, e.g. a space or a newline) in the
  encoded string is `ErrBadLiteral`.
- Decoding accepts any string that follows these shapes, including
  non-canonical ones such as `%41` for `A` or lowercase hex digits.

Error values must be built as

```go
fmt.Errorf("%w at offset %d", ErrX, off)
```

where `off` is the 0-based byte index in `s` at which the offending token
starts (the `%`, the `~`, or the bad literal byte). So for input `abc%4` the
error message is exactly `tagrle: bad escape at offset 3` and
`errors.Is(err, ErrBadEscape)` is true. On error `Decode` returns a nil slice.

`Decode("")` returns a slice of length 0 and a nil error.
