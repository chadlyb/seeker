### D1: `div`/`mod` panic on `MinInt64 / -1` instead of returning a value
- Location: `tinyvm.go`, `execute` (the `div` and `mod` cases, which call `floorDiv`/`floorMod`)
- Trigger: `push -9223372036854775808` then `push -1` then `div` (or `mod`). Equivalently any program that ends up dividing `MinInt64` by `-1`.
- Expected: The spec says `div` implements `floor(a / b)` and that "Arithmetic wraps around on overflow like Go `int64`." So `Run` must return normally (a wrapped value and/or nil error); it must not crash. Runtime behavior is supposed to be confined to the listed runtime errors.
- Actual: `floorDiv` runs `q := a / b`. In Go, `int64` division `MinInt64 / -1` does **not** wrap — it panics with `runtime error: integer divide overflow`. That panic escapes `Run` and crashes the caller instead of returning output/error. `floorMod` has the same problem because it calls `floorDiv` (and its `a % b` also panics for `MinInt64 % -1`).
  - Note the examples in the spec (`-7 2`, `7 -2`, `-7 -2`) are all handled correctly by `floorDiv`/`floorMod`; only this overflow boundary panics.
- Fix: Guard the overflow case in `floorDiv` (and `floorMod`) before dividing, e.g.:
  ```go
  func floorDiv(a, b int64) int64 {
      if a == math.MinInt64 && b == -1 {
          return math.MinInt64 // wrap like Go int64; no panic
      }
      ...
  }
  ```
  and in `floorMod` return `0` for that case (since `a - b*floor(a/b)` wraps to `0`), or otherwise special-case it so neither `a/b` nor `a%b` is evaluated with `MinInt64` and `-1`.