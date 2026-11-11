# The ghost pass: design

A plan for TODO item 2: start expert reads earlier by running dry passes further ahead, lossless. Terms are in [GLOSSARY.md](../../GLOSSARY.md).

## The problem it targets

In exact mode, the session's replies wait about 17 ms per token on expert reads ([probe-chain log](../logs/probe-chain-20261110.txt), depth 2). The `miss_causes` counters say where the misses come from, per token:

- **8.6 fresh misses at layers the probe didn't run for.** The probe runs only after a layer with misses. These misses follow layers where every expert was cached, so nothing guessed them.
- 5.2 probe prefetches still in flight when their layer routes.
- 0.6 fresh misses the probe named wrong.

Read wait at layers with fresh misses is 14.75 ms per token; at layers waiting only on reads in flight, 4.14 ms. So the target is the unprobed misses: they need guesses made several layers earlier.

## Why not ghost rows in the verify batch

The first idea was to run the next DSpark round's draft rows inside each verify forward, without waiting for their reads, and trim them away. That pays for itself only if a row is cheap. It isn't yet: on `decode700p600`, one row costs 33.5 ms and two cost 49.8, so each extra row adds about 16 ms of GPU time ([batch log](../logs/batch-replay-decode700p600-20261109.txt)). The per-row loops of small kernels cause most of that (TODO item 6). An extra row would cost about as much as the read wait it removes.

## The design: dry layers in place of the filler

While a layer waits for reads, the GPU runs the filler, a kernel that only keeps the clock up. That is about 17 ms per token of free GPU time. The ghost pass spends it on dry layers instead:

1. At a layer that waits, the probe runs as now: the next layer's attention and router, dry, on the provisional output.
2. **While the layer's own reads are still pending,** the CPU encodes one more dry layer, each in its own small command buffer with a mark after it, as the chained probe does at depth 2 and up. Each layer's picks are prefetched as guesses the moment its mark passes.
3. **When the reads land, it stops.** No new dry layer gets encoded, and the real layer continues. At most one dry layer is in the GPU's queue at that moment, so the real work waits at most one dry layer's time.
4. It stops early at an Engram layer, at the last layer, or after a cap on the depth.

This differs from `--probe-depth N` in one way. The chain's length follows the wait, not a fixed depth: a long wait buys many layers, and a short one buys none past the first. Depth 3 was slower than depth 2 because all the dry layers were encoded up front and the real layer had to wait for them all.

This reaches the unprobed misses when a miss layer comes before a run of all-hit layers: the chain continues across those layers into the next miss layer.

### What carries over from the chained probe

- Dry passes keep their own top-k, candidate mask and compressor cursors (`probe_topk`, `probe_cand`, `probe_source`, `probe_index_k`). Both bugs found on 2026-11-10 would break any pass that runs layers ahead (TODO item 1).
- Each dry layer after the first takes the previous dry layer's shared expert alone. Its picks name 80–83% of the real experts two layers ahead; accuracy further out is unmeasured and will decide the depth cap.
- `probe_ids` already has a row per layer, and `probe_for[t]` records how far ahead a layer was guessed.

## Measured: not worth building now

Measured on 2026-11-10 ([log](../logs/ghost-measure-20261110.txt); `dsn_run` prints `probe_by_distance`, `dry_layers` and `read_waits`):

1. **A dry layer costs about 0.46 ms of GPU time.** It runs a layer's whole attention block, its hc ops and its router. Probe startup (the copies, `moe_sum`, `hc_post`) costs only about 0.05 ms. Source: a cached replay of `decode700p600` with `--probe-route --probe-always`, which probes at every layer (37 dry layers per token): 48.8 ms of GPU per token against 31.8 without. The `long1200` runs with `--fill 0` suggested twice that, but with no filler the GPU likely ran at a lower clock.
2. **Picks lose accuracy with distance.** Share of misses named, at depth 8 in measure-only mode:

   | Layers ahead | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | Session | 90% | 67% | 56% | 49% | 44% | 38% | 35% |
   | `long1200` | 91% | 65% | 54% | 49% | 39% | 34% | 29% |

3. **The session's read waits are short.** Per token, at the default depth 2: 2.4 waits under 1 ms, 6.3 of 1–2 ms, 1.4 of 2–4 ms and 0.2 of 4–8 ms. A typical wait is about 1.6 ms, and the probe at depth 2 already fills most of it.

So the ghost pass would find room for about 5–8 more dry layers per token, 3–5 layers ahead, where it names half the misses or fewer. Estimated gain: 1–2 ms per token, under 4%. The reads land too fast for the waits it needs.

Both runs at depth 8 left outputs bit-identical (`long1200`: 0 of 1,200 hashes differ; the session: 0 of 12,305), so the dry-pass fixes hold far ahead.

What it points to instead: dry layers cost what real attention costs, so making attention cheaper helps both. And GPU time is now the larger half of each step (TODO item 6).

## The questions it answered

1. **What does one dry layer cost on the GPU?** The chain at depth 2 added 1.9 ms of GPU wait per token, but the number of extra dry layers isn't logged. Measure it with `--profile`, or count far layers in the `probe` event.
2. **How far ahead do the picks stay useful?** Run `--probe-route --probe-depth 8` (measure only, so outputs don't change) and print the named share by distance.
3. **How much filler time is there per token, and in how many waits?** Few long waits favor the ghost; many short ones don't.

If a dry layer costs about 1 ms and the picks stay above about 70% for 4–5 layers, build it. If not, the next lever for exact mode is GPU time (TODO item 6), which also speeds up the no-wait mode.

## The check

Outputs must stay bit-identical: compare `logits_hash` on `decode160` (including `--batch 6 --trim`), on `long1200` (against `/tmp/l12-exact.jsonl`) and on the session (against `/tmp/sess-merged.jsonl`). Speed comes from the session's reply tok/s, against 18.6 at depth 2.

## Later: across the token boundary

Misses at layers 0–5 of a token can be guessed only from the next token, which isn't known until the head runs. DSpark knows a likely next token earlier, from its draft. A ghost pass over the first layers of the drafted token could run during waits late in the verify forward. Build this only if the in-token ghost works and early-layer misses are a large share of what's left.
