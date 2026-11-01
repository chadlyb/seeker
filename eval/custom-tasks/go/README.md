# Custom Go tasks

Twelve original Go tasks in the Terminal-Bench / Harbor task format, written to
probe real coding ability on problems that cannot have been memorised: every
spec, file format, rule set and bug is invented for this suite. All tasks use
the Go standard library only and run fully offline.

| Task | Difficulty | Category | What it probes | Expert est. |
|------|-----------|----------|----------------|-------------|
| `tagrle-codec` | easy | implement-from-spec | Byte-exact implementation of an invented run-length text codec: token shapes, chunking of long runs, lenient decoding, sentinel errors with exact offsets. | 15 min |
| `logtally-cli` | easy | cli-tool | A CLI that walks `/app/data`-style directories, validates log lines against a strict format, aggregates per component with exact sort/tie-break rules, flags, exit codes and stderr messages. | 20 min |
| `agenda-bugfix` | easy | bug-fixing | Three bugs in a small interval/free-window library, reported only as symptoms (lost busy time, phantom empty window, midnight rejected); the documented contract must be preserved. | 15 min |
| `tinyvm-interp` | medium | implement-from-spec | Two-pass assembler + interpreter for an invented stack machine: labels, calls, floored div/mod, step and depth limits, a strict error-precedence order and exact messages. | 45 min |
| `ordered-pool` | medium | concurrency | Generic worker pool that returns results in input order with bounded concurrency *and* bounded read-ahead, panic recovery, precise cancellation and no goroutine leaks; gate-driven tests under `-race`. | 45 min |
| `heatcache` | medium | data-structure | Bounded cache with an invented eviction policy (heat, insertion-seq tie-break, pins, global decay) and an O(log n) performance bound checked by a 1M-operation workload plus a differential test against a naive model. | 40 min |
| `throttle-bugfix` | medium | bug-fixing (concurrency) | Four concurrency bugs in a tick-driven token-bucket limiter (data race, refill off-by-one, lost wake-up on Close, missing re-check after wake-up), described as symptoms; verified under `-race`. | 35 min |
| `conf-includes` | medium | refactor-extend | Extend an existing config parser with variable interpolation, `@include` with cycle detection and path-prefixed errors, while regression tests pin every existing behaviour. | 45 min |
| `rowql` | hard | implement-from-spec (multi-component) | Pipeline query language over CSV tables: lexer, parser, typed evaluator with null semantics, stable multi-key sort, grouping/aggregates, exact number formatting, plus a CLI; ~100 assertions on queries and errors. | 2.5 h |
| `logkv-store` | hard | implement-from-spec (storage) | Append-only key/value store with an exact binary record format, CRC-based torn-tail recovery vs. corruption detection, atomic compaction via rename, and concurrent access. | 2 h |
| `dagrun` | hard | concurrency | DAG executor with bounded parallelism, deterministic lexicographic start order, fail-fast vs. skip vs. cancel status semantics, panic recovery and graph validation; gate-driven deterministic tests. | 1.8 h |
| `stencil-bugfix` | hard | bug-fixing (multi-file) | Six bugs across a 1,200-line template engine (lexer trimming, parser elif handling, loop scoping, loop.last, default filter, len), reported as symptoms; the whole language spec is tested end to end. | 1.7 h |

## Layout of each task

```
<task>/
  task.toml              # Harbor metadata (name custom-go/<task>, difficulty, timeouts, 2 CPUs / 4 GiB, no internet)
  instruction.md         # the complete spec the agent sees; everything the tests check is stated here
  environment/
    Dockerfile           # FROM golang:1.25-bookworm, GOTOOLCHAIN=local GOFLAGS=-mod=mod GOPROXY=off, COPY app/ /app/
    app/                 # go.mod (no requires) plus any starter code / data copied into /app
  solution/solve.sh      # reference solution written into /app via heredocs
  tests/
    test.sh              # verifier entry point
    *_test.go            # hidden Go tests (external test packages)
```

## How verification works

`tests/` is only mounted at verification time, so the agent never sees the
tests. `tests/test.sh`:

1. deletes every `*_test.go` under `/app` (the agent's own tests and any starter
   tests are replaced, which also avoids name clashes),
2. copies the hidden `_test.go` files into the right package directory,
3. runs `go test -race -count=1 -json ./...` (or a narrower package) with the
   output saved under `/logs/verifier/`,
4. counts `pass`/`fail` test events and prints `PASSED x/y` so partial progress
   is visible,
5. writes `1` to `/logs/verifier/reward.txt` only if `go test` exited 0 with at
   least one passing test and no failing one, otherwise `0`.

CLI tasks (`logtally-cli`, `rowql`) build the binary inside the test's
`TestMain` with `go build` and exercise it through `os/exec`, so a program that
does not compile fails every test. Concurrency tasks are checked under the race
detector with gate/channel-driven tests: timeouts (several seconds) are only
used to detect hangs, never as a success condition, and performance bounds carry
a large margin (for example 20 s for a workload that takes about a second).

Nothing in this directory has been executed yet: the Docker image must be
pinned by digest (see the `TODO` in each Dockerfile) and the reference
solutions validated against the hidden tests before the tasks are used.

## Validation (2026-10-26)

All 12 tasks validated in the eval VM with [vm/validate-tasks.sh](../../vm/validate-tasks.sh), on `golang:1.27-bookworm` pinned by digest (see PINS.md): each task's hidden tests **fail on the untouched starter** (reward 0) and **pass after the reference solution** (reward 1). Every test suite finishes in under 3 s; heatcache's performance test takes 0.85 s against its 20 s bound.

| Task | Starter | Reference |
|---|---|---|
| agenda-bugfix | 10/17 | 17/17 |
| conf-includes | doesn't compile (new API missing) | 26/26 |
| dagrun | doesn't compile | 20/20 |
| heatcache | doesn't compile | 16/16 |
| logkv-store | doesn't compile | 36/36 |
| logtally-cli | 0/9 | 9/9 |
| ordered-pool | doesn't compile | 14/14 |
| rowql | 0/8 (CLI tests); library tests don't compile | 23/23 |
| stencil-bugfix | 22/30 | 30/30 |
| tagrle-codec | doesn't compile | 9/9 |
| throttle-bugfix | 10/16 | 16/16 |
| tinyvm-interp | doesn't compile | 20/20 |

Fixed during validation: ordered-pool's `TestStartsInIndexOrder` read all start signals before any results, which a correct pool must block on (read-ahead bound); rowql's `TestDeriveAndArithmetic` derived `note + 1` before filtering, a type error on rows with text notes.

**Build images with a full tar stream** (`tar -C environment -cf - . | docker build -`), not a directory context: BuildKit's incremental context sync once gave logkv-store rowql's same-size, same-mtime `go.mod`. For model runs, prebuild the images that way and set `docker_image` in task.toml so Harbor doesn't build them.
