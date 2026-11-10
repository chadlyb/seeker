# Speed brainstorm for dsnative (2026-11-10)

Ideas for reaching 20–25 tok/s in real agent decoding, from a brainstorm with another model run (Fable, high effort), given the measurements in [TODO.md](../TODO.md) as of the no-wait sweep. Kept as raised, with our checks of its claims below. Nothing here is measured yet unless a check says so.

## Our checks of its framing

- **"Plain decoding is lead-time-bound, not SSD-bound": right.** 20.8 reads × 18.8 MB = 391 MB per token, 28–33 ms of SSD time at 12–14 GB/s, in a 57.6 ms step: the drive is idle about half the time. The verify batch is the case that's SSD-bound (99 misses in 156 ms).
- **"More guesses trade 3:1 at the margin, not 1:1": right.** From 3 to 4 guesses, reads rose 3.8 per token and misses fell 1.3 (TODO.md, the guess sweep).
- **"DSpark was measured at 80 GiB against plain at 95": not quite.** In the `dsn_gen` runs both plain (15.75 tok/s) and DSpark (16.2–16.5) ran at 80 GiB, so that comparison is fair. The 17.4 tok/s figure is the session benchmark at 95 GiB. DSpark at 90 GiB hasn't been tried.
- **"`IO_SPLIT=2` took the reference from 12 to 14 GB/s": doubtful.** PERFORMANCE.md's sweep found `IO_SPLIT` 2 and 4 no faster in decode (10.83 and 10.77 tok/s against 10.89). It may still matter for a single isolated read, which idea 4's microbenchmark would show.

## Its ideas, lossless, in its ranking

1. **Provisional routing from the hits-first partial sum.** At a layer with misses, while waiting, run layer L+1's attention and router on the hits-only output and issue L+1's missing experts at once; the exact pass follows unchanged, so outputs don't change. Its estimate: 6–10 ms per token off the read wait, 19–21 tok/s. First experiment: log, at each miss layer, how often L+1's router on the hits-only output picks the same experts as the exact pass.
2. **A "ghost" pass running ahead, whose only output is prefetch.** Most usefully as no-wait ghost rows inside a DSpark verify forward: the next round's draft rows run lossy, read everything they miss, and are trimmed away; the next round's exact rows find their experts already read. It also argues ghost argmaxes could correct the first wrong draft and raise acceptance. Its estimate: 21–25 tok/s, lossless, since emitted tokens come only from exact rows. First experiment: the routing overlap between the no-wait "never" policy and the exact run, per layer, on the session.
3. **Demand reads first, and abandon wrong guesses.** Issue guesses as small chunks behind a demand-first queue, and stop a guess's remaining chunks once its layer routed without it. That would make guessing two layers ahead affordable. First experiment: a pread microbenchmark (1 MB against 18.8 MB reads), then the guess sweep again.
4. **Split a lone record into 2–4 parallel reads,** if one 18.8 MB read doesn't reach the drive's full speed. Same microbenchmark.
5. **Past the 100 GiB cliff:** the cache as an `MTLHeap` with placement buffers, or a residency set, so Metal doesn't keep 112 GiB resident per command buffer; and stop pinning the 4.8 GB of draft experts. Its estimate: 1.5–2 fewer misses per token, 3–4 ms.
6. **GPU trims:** `attn_core` with simdgroup matrix ops, fusing `hc_mix`, `hc_pre` and the norm, the router matvecs at full bandwidth, a GPU-side slot table to skip the routing sync when every expert is cached. About 5 ms together.
7. **A second drive for guess reads** (hardware, so ask first), after idea 3 shows whether contention is the cost.

Not worth more time, in its view: cache policy, splitting records further, wider next-layer guessing without idea 3.

## Its ideas for better lossy policies

- **A deadline instead of a skip:** skip an expert only if its read won't land within X µs; many waits are for reads that are nearly done.
- **Centroid substitution:** replace a skipped expert with its mean output over a trace (one 5,120-vector per expert, about 160 MB), times its routing weight.
- **Per-layer budgets:** measure each layer's sensitivity to one dropped expert, and let only the insensitive layers skip.
- **Low-bit or low-rank copies:** a 2-bit copy halves a read; a rank-8 sketch (about 250 KB per expert, 3.8 GB for all) would fit in memory and turn a skip into an approximation.

## Its suggested order

1 (one measurement) → 3 and 4 (microbenchmark, then the guess sweep) → 5's heap experiment → 2 → 6. If idea 1's router agreement is above about 85%, idea 2 is the path to 20–25 tok/s; below about 60%, rely on 3–5 and the GPU trims, for about 19–21.
