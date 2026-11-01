### D1: Comparison operators are not left-associative
- Location: parser.go, `parseComparison`
- Trigger: `from t | where 1 = 1 = 1`
- Expected: Spec says "binary operators are left-associative"; comparison is a precedence level with binary operators, so `1 = 1 = 1` parses as `(1 = 1) = 1`, which evaluates `true = 1` → `ErrType`.
- Actual: `parseComparison` parses at most one comparison operator and returns; the second `= 1` is left as a trailing token, so `parseQuery` returns `ErrSyntax`. Callers checking `errors.Is(err, ErrType)` get false.
- Fix: Turn the `switch` in `parseComparison` into a `for` loop that keeps consuming comparison operators and folding left, just like `parseAddSub`/`parseMulDiv`.

### D2: `take`/`skip` reject `1.0` but the spec's `INT` check is "no fractional part" applied to a literal that lexed with a dot
- Location: parser.go, `parseTake` / `parseSkip`
- Trigger: `from t | take 5.0`
- Expected: Spec: "`take`/`skip` with a non-integer... is a syntax error"; `INT := number literal without a fractional part`. `5.0` lexes as a single number literal containing `.`, so under a literal reading it is not an `INT` → `ErrSyntax`. (This may be defensible, but see Actual.)
- Actual: The check `strings.ContainsRune(t.Value, '.')` rejects it as syntax error. Whether this is "correct" hinges on whether `5.0` "has a fractional part"; the spec's phrasing ("without a fractional part") most naturally refers to the *value*, and `5.0` is integral. Treat as a spec ambiguity, not a hard defect.
- Fix: If integral-valued floats are meant to be accepted, parse the token with `ParseFloat` and accept when `math.Trunc(f)==f`; otherwise document the literal-based reading. (Low confidence — omit if the literal reading is intended.)

### D3: Group-key serialization ignores null separator ambiguity
- Location: eval.go, `evalGroup`
- Trigger: Two-column group `group a, b agg n=count()` where `a` is text `"x\x00\x03y"` and `b` is text `""` vs. `a` is text `"x"` and `b` is text `"y\x00\x03"`-style collisions across the `0x00`,`kind` boundary.
- Expected: Spec: "two values are equal if they have the same type and the same formatted text" applied per column, so no collision across column boundaries.
- Actual: The key concatenates `0x00`, kind byte, and `Format()` per column with no length-prefix or escaping; text containing `0x00` and a kind-byte value can collide across column boundaries, merging distinct groups.
- Fix: Length-prefix each component (write `len` then bytes) or use a `[]struct{kind; s}` slice as the map key instead of a concatenated string.

### D4: CLI treats a directory entry as a table even if not a regular file
- Location: cmd/rowql/main.go, `loadTables`
- Trigger: A `.csv` entry that is a symlink (or other non-regular file) in `DIR`.
- Expected: Spec: "every **regular file** directly in `DIR` whose name ends in `.csv` is loaded".
- Actual: The code only skips `entry.IsDir()`; symlinks and other non-regular entries ending in `.csv` are read and turned into tables (or cause a read error), contrary to "regular file".
- Fix: Check `entry.Type().IsRegular()` (or `entry.Info()`'s `Mode().IsRegular()`) and skip non-regular entries.

### D5: `parseTake`/`parseSkip` use `Atoi`, so extremely long integer strings become a syntax error instead of an integer
- Location: parser.go, `parseTake` / `parseSkip`
- Trigger: `from t | take 99999999999999999999`
- Expected: Spec says `INT := number literal without a fractional part`; a long integer is still an `INT` (semantically "all rows if n is larger").
- Actual: `strconv.Atoi` overflows and returns an error, so the code returns `ErrSyntax`; the spec would treat this as a valid integer meaning "take all rows".
- Fix: Parse with `strconv.ParseUint`/`big.Int` or clamp on overflow to `math.MaxInt` rather than erroring.

### D6: `parseCSVFile` accepts ragged records only when the reader is configured to; the CLI never enforces `len(row) == len(Columns)`
- Location: cmd/rowql/main.go, `parseCSVFile`
- Trigger: A CSV whose data rows have more/fewer fields than the header (relying on `encoding/csv` default `FieldsPerRecord` behavior being bypassed somewhere) — actually `csv.Reader` default `FieldsPerRecord = 0` *does* enforce uniformity, so this is not reachable via defaults.
- Expected: N/A.
- Actual: N/A — retracted.

### D7: Result table with zero columns but multiple rows prints only one line
- Location: cmd/rowql/main.go, `main`
- Trigger: `from t | drop a, b` where `t` has exactly columns `a,b` and 3 rows.
- Expected: Spec: "the header row, then every data row ... a table without columns prints a single empty line, which is what `csv.Writer.Write` produces for an empty record". This explicitly says a table without columns prints a single empty line — i.e., one line regardless of row count.
- Actual: The code matches the spec here (`len(Columns)==0` → one `Write([]string{})`). Retracted — not a defect.

(Several candidates above turn out not to be defects under a literal spec reading; only D1, D3, D4, D5 remain as confident findings.)

**Final list of confident defects (most severe first):**

### D1: Comparison operators are not left-associative
- Location: parser.go, `parseComparison`
- Trigger: `from t | where 1 = 1 = 1`
- Expected: "binary operators are left-associative" — should parse as `(1 = 1) = 1` and evaluate to `ErrType` (`true = 1`).
- Actual: Stops after one comparison; the second `= 1` is left trailing → `ErrSyntax`.
- Fix: Replace the `switch` with a `for` loop folding comparison operators left.

### D2: `take`/`skip` reject integral float literals like `5.0`
- Location: parser.go, `parseTake` / `parseSkip`
- Trigger: `from t | take 5.0`
- Expected: `INT` is "number literal without a fractional part"; `5.0` is integral-valued, so arguably acceptable as an integer argument.
- Actual: Any `.` in the token is rejected → `ErrSyntax`.
- Fix: Parse with `ParseFloat` and accept when `math.Trunc(f)==f` (and `f` fits an int).

### D3: Group-key string serialization can collide across column boundaries
- Location: eval.go, `evalGroup`
- Trigger: Text group values containing `0x00` and bytes matching `ValueKind` values, arranged so column boundaries alias.
- Expected: "two values are equal if they have the same type and the same formatted text" — per-column equality, so no cross-column collision.
- Actual: Plain concatenation of `0x00`+kind+format with no length prefix/escaping can merge distinct groups.
- Fix: Length-prefix each component or key the map with a typed slice.

### D4: CLI loads non-regular `.csv` entries (e.g. symlinks)
- Location: cmd/rowql/main.go, `loadTables`
- Trigger: A `.csv` symlink in `DIR`.
- Expected: "every **regular file** directly in `DIR` whose name ends in `.csv`".
- Actual: Only `entry.IsDir()` is filtered; symlinks/non-regular entries are read.
- Fix: Also require `entry.Type().IsRegular()`.

### D5: `take`/`skip` overflow large integer literals to syntax error
- Location: parser.go, `parseTake` / `parseSkip`
- Trigger: `from t | take 99999999999999999999`
- Expected: `INT` accepts any number literal without a fractional part; "all rows if n is larger".
- Actual: `strconv.Atoi` overflows → `ErrSyntax`.
- Fix: Parse as unsigned/big and clamp to `math.MaxInt` instead of erroring.