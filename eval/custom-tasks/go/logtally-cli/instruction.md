# logtally: tally log lines per component

Build a command-line tool in Go that summarises `.log` files under a directory.

## Where the code goes

- A Go module exists at `/app` (`go.mod`, module path `logtally`, Go 1.25).
  Standard library only; do not change the module path.
- Put the program in package `main` at `/app/cmd/logtally/main.go` (additional
  files in that directory or extra packages under `/app` are fine). It must build
  with `go build ./cmd/logtally` from `/app`.
- Sample input lives in `/app/data/sample` (see the expected output at the end).
- Any `_test.go` files you write are removed before verification.

## Usage

```
logtally [-min N] [-top K] DIR
```

1. Parse flags with the `flag` package. Exactly one positional argument `DIR`
   is required. If it is missing or there are extra positional arguments, print
   `usage: logtally [-min N] [-top K] DIR` to stderr and exit with status 2.
   (Flags before the positional argument, as in the usage line, are sufficient.)
2. If `DIR` does not exist or is not a directory, print
   `logtally: <DIR>: not a directory` to stderr (with `<DIR>` exactly as given on
   the command line) and exit with status 2.
3. Walk `DIR` recursively. Process every regular file whose name ends in `.log`
   (case-sensitive: `a.LOG` is ignored). Other files are ignored. Files may be
   processed in any order. If a `.log` file cannot be read, print
   `logtally: <path>: <error>` to stderr and exit with status 1.
4. Split each file into lines on `\n`. A trailing `\r` on a line is removed. A
   final line without a terminating newline still counts. Lines that are empty
   or consist only of whitespace are ignored entirely (they are not counted as
   lines). Every other line counts toward `lines`.

   A **well-formed** line has the shape

   ```
   <timestamp> <LEVEL> <component>: <message>
   ```

   Concretely, split the line with `strings.SplitN(line, " ", 4)`. The line is
   well-formed if and only if:
   - there are at least 3 parts;
   - part 1 parses with `time.Parse(time.RFC3339, part)`
     (for example `2025-03-01T12:00:00Z` or `2025-03-01T12:00:00+02:00`);
   - part 2 is exactly one of `DEBUG`, `INFO`, `WARN`, `ERROR`;
   - part 3 is a component name followed by a single trailing `:`, where the
     component name is non-empty and consists only of ASCII letters, digits,
     `_`, `.` and `-`.
   - The 4th part, if present, is the message and is not inspected. A line that
     ends right after the colon (empty message) is well-formed.

   Any other non-blank line is **malformed**: it counts toward `lines` and
   `malformed` and is not attributed to any component.
5. Aggregate per component over all files: `total` (well-formed lines with that
   component), `errors` (those with level `ERROR`) and `warns` (level `WARN`).
6. Print to stdout:
   - one line per component, sorted by `total` descending, then by component
     name ascending (byte-wise), formatted as four tab-separated fields:
     `component<TAB>total<TAB>errors<TAB>warns`;
   - only components with `total >= N` are printed (`-min N`, default 1);
     after that filter, if `K > 0` only the first `K` lines are printed
     (`-top K`, default 0 meaning no limit);
   - finally one summary line
     `files=<nfiles> lines=<nlines> malformed=<nmalformed>` where `nfiles` is
     the number of `.log` files processed (including empty ones) and the other
     two are totals over all files as defined above.
   - Exit with status 0.

Nothing else may be written to stdout. Every output line ends with `\n`.

## Example

For `/app/data/sample` the exact output of `logtally /app/data/sample` is:

```
db	3	2	0
http	3	0	1
worker-1	2	0	0
cache.l1	1	0	0
files=2 lines=11 malformed=2
```

(`notes.txt` is ignored; the `FATAL` line and the free-text line are malformed.)
