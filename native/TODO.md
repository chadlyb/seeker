# dsnative TODO

Milestones in order, numbered so that other notes can name them. Each one ends with a check against the reference runtime or a measurement. Design: [ARCHITECTURE.md](ARCHITECTURE.md). New to the work? Start with the [handoff](docs/handoff-20261110.md): environment, workflow, test recipes and where things stand.

## Next

Where a reply token's time goes now (session benchmark, 95 GiB, 17.4 tok/s): about 24 ms waiting on expert reads and 34 ms of GPU work, one after the other. The SSD is busy only about half the step: reads start too late, because a layer learns its experts only when it routes. So the lossless levers are **lead time for reads** first, then GPU time. Ideas and their reasoning: [docs/speed-brainstorm-native.md](docs/speed-brainstorm-native.md).

### Lossless, in order

1. **Provisional routing: built, +5% so far.** At a layer waiting on reads, right after its cached experts, the next layer's attention and router run on the provisional output (the shared expert and the cached experts only), as a dry pass that changes no state (`attention(..., dry)` puts back the compressors' counts and tail and skips the window update; the probe has its own streams and mixes). `dsn_run --probe-route` only scores its picks; `--probe-prefetch` also reads them as cold guesses the moment the GPU passes the probe's mark, in one polling loop with the layer's own reads (`wait_reads_and_probe`); `--probe-prefetch-late` reads them once the layer's own reads have landed. Outputs stay bit-identical in every variant (`long1200`: 0 of 1,200 logits hashes differ; the session: the same top token at all 12,305 steps). Logs: [long1200 runs](logs/probe-long1200-20261110.txt), [session](logs/probe-prefetch-session-20261110.jsonl).
   - **The probe is accurate:** it names 95% of the next layer's experts and **90% of its misses**, on both benchmarks; 70–75% of misses fall on a layer right after a miss layer, where it runs. It costs nothing measurable when it only measures.
   - **Speed:** on `long1200` (19 misses per token; exact 13.35 tok/s): early prefetch 13.45 with the old guesses, 14.62 (+9.5%) without them; late 13.85 and 14.25. On the session's replies (exact 17.1): early, no old guesses, **18.0 (+5%)**: misses 11.7 → 9.7, reads 20.8 → 16.6, read wait about 24 → 14.9 ms, but GPU wait 30 → 37.6 ms; late 17.8.
   - **The probe makes the old next-layer guesses redundant,** and they cost SSD time, so `--spec-k 0` goes with it.
   - **Waiting on the mark and the reads together gained nothing** ([log](logs/probe-merged-wait-20261110.txt)): `long1200` 14.56 tok/s (68.7 ms; the blocking wait 68.4), session replies 18.02 (18.0), outputs bit-identical (0 of 1,200 hashes differ). The blocking wait for the picks overlapped reads already in flight, and the picks' reads start at the same moment either way; it only mattered when a layer's reads landed before the probe finished, which is rare. The loop stays as the base for item 3. Its accounting differs: waiting on the probe while reads are in flight now counts as read wait (session: read 20.4, GPU 30.4 ms per token).
   - **What eats the gain:** on `long1200`, the early reads competed with the layer's own; the read queue (item 3) fixed that. On the session, the misses the probe can't reach in time. Next: the ghost pass (item 2), which takes the same idea a whole token ahead.
   - **Where the session's misses come from** ([log](logs/probe-chain-20261110.txt); `dsn_run` prints a `miss_causes` event). Per token, routed experts not ready when their layer routes: **8.58 fresh misses at layers the probe didn't run for** (it runs only after a layer with misses, so these follow all-hit layers), 5.19 probe prefetches still in flight, 0.58 fresh misses the probe named wrong. Read wait: 14.75 ms per token at layers with fresh misses, 4.14 at layers waiting only on reads in flight. So most of the wait is misses nothing guessed in time.
   - **The chained probe: built, exact, +1–2%** ([log](logs/probe-chain-20261110.txt)). `--probe-depth N` continues the dry pass N layers past a miss layer, each on the previous one's shared expert alone. At depth 2, session replies **18.58 tok/s** (18.15–18.41 at depth 1), fresh misses 9.2 → 8.0 per token, read wait 19.4 → 17.0 ms, but GPU wait 30.4 → 32.3 ms; `long1200` 15.51 (15.36). Depth 3 is slower than 2 on `long1200` (15.43). The farther layers' picks name 80–83% of their experts. Bit-identical: `decode160` at depths 1–4 and with `--batch 6 --trim`, `long1200` at 1–3 (0 of 1,200), the session at 2 (0 of 12,305). Depth 2 is the default.
   - **Two bugs it found in dry passes,** both fixed. (1) Only layers 2, 8, 14, 20, 24, 28, 32 and 36 run the indexer; the other compressed layers attend with the top-k the last index layer left in the shared `e->topk`, and layer 20 writes the shared candidate mask. A dry index layer two or more ahead overwrote them, and the real layers in between read its top-k (first divergence: real layer 19 after a dry layer 20). Depth 1 was safe only because the next real layer is the dry one, which rewrites them first. Dry passes now use their own `probe_topk` and `probe_cand`, seeded from the real ones. (2) Dry passes restored the real compressor cursors (`cur_source`, `cur_index_k`), so a dry layer after a dry source layer read the wrong compressor; early in a token that gave garbage and a router id of -1, which `speculate` read past an expert file's end with. The probe now has its own cursors, and `speculate` skips ids out of range. Both matter for any pass that runs layers ahead, the ghost pass included.
   - **The lite probe and probing after every layer: built, exact, slower** ([log](logs/gpu-trims-20261110.txt)). A lite dry layer skips attention and the shared expert, so only the hc mixes and the router run: 0.07 ms of GPU against 0.46 for a full one, but it names fewer misses (on `long1200`, 76% one layer ahead against 91%, 54% two ahead against 65%). `--probe-full N` runs the first N dry layers in full and the rest lite; `--probe-lite` runs them all lite; `--probe-always` also probes at layers that didn't wait, all lite and without waiting for the probe (its reads start when the CPU next sees the GPU past its marks). Session replies, against 18.58 tok/s for the full probe at depth 2: full 1 then lite to depth 4, 18.36; lite to depth 4, 16.99; after every layer, 17.43 (13.70 when it still waited for the probe). Probing after every layer halves fresh misses (8.2 to 4.3 per token), but its guesses more than double the reads (18 to 44 per token, 23 dropped), and the extra prefetches are still in flight when their layer routes (9.5 per token): the lead time is less than a read takes. All off by default.
2. **The ghost pass: designed, measured, not worth building now** ([docs/ghost-pass.md](docs/ghost-pass.md), [log](logs/ghost-measure-20261110.txt)). The idea: during read waits, spend the filler's GPU time on more dry layers. But a dry layer costs about 0.46 ms (a whole attention block), the session's waits are mostly 1–2 ms (which the depth-2 probe already fills), and 3 or more layers ahead the picks name half the misses or fewer. Estimated gain under 4%.
3. **Demand reads before guesses: built; +6% on `long1200`, +0.7% on the session.** Abandon a guess's remaining reads once its layer routed without it, so guessing two layers ahead stops competing with demand. `dsn_pread` ([log](logs/pread-bench-20261110.jsonl), 20 rounds, random records, `F_NOCACHE`):
   - **Throughput:** one whole 18.8 MB record lands in 1.53 ms (12.3 GB/s); 8 or more at once reach 13.2–14.0 GB/s. Chunks of 512 KiB to 8 MiB match whole reads with 8 or more workers; with 4 workers, chunks of 1 MiB or less fall to 9–10 GB/s.
   - **Whole reads share the drive evenly,** so concurrent records all land near the end: 16 records land at 20 ms on average, against 11.6 ms for 1 MiB chunks taken in order by 8 workers. The batch still ends at 21.5–22 ms either way.
   - **Demand-first cuts the wait behind guesses** (guesses queued 1 ms before the demand reads; 1 MiB chunks, 8 workers):

     | Guesses, demand | Whole (now) | FIFO chunks | Demand first | Guesses land (demand first) |
     |---|---:|---:|---:|---:|
     | 2, 1 | 3.6 ms | 3.2 | **1.9** | 4.3 |
     | 2, 2 | 5.1 | 4.5 | **3.3** | 5.6 |
     | 6, 1 | 9.1 | 8.5 | **1.9** | 9.6 |
     | 6, 2 | 10.4 | 9.9 | **3.2** | 10.9 |
     | 6, 4 | 13.2 | 12.6 | **5.9** | 13.5 |

     Demand reads land as if alone, and guesses still finish within about 0.5 ms of the whole-read time. 2 MiB chunks give 0.4–0.5 ms worse demand times.
   - **Built: the read queue** ([src/readq.c](src/readq.c)): a persistent pool of 8 workers (ds4 uses 9; see [ds4-survey.md](docs/ds4-survey.md)), 1 MiB chunks, two levels. A guess the layer routes to moves up to demand; a guess the layer didn't route to drops its unread chunks, and its slot is emptied. `dsn_run --read-workers N --read-chunk-kib K (-1: whole) --read-fifo` select other settings. Outputs stay bit-identical: `decode160` with `--batch 6 --trim` (0 of 152 hashes differ), `long1200` in every variant (0 of 1,200), the session at `--spec-k` 0 and 3 (0 of 12,305) ([log](logs/readq-20261110.txt)).
   - **`long1200`** (heavy misses), `--probe-prefetch --spec-k 0`: **15.35 tok/s**, against 14.51 for whole records in one FIFO queue (+5.8%); read wait 35.6 → 32.5 ms. Plain `--spec-k 3`, no probe: 14.43 (13.78 on the GCD reads). On top of the probe, guesses now help a little: `--spec-k` 1, 2, 3 give 15.25, 15.43, **15.54**, with 1.9–6.1 guesses dropped per token.
   - **The session's replies barely move:** **18.15 tok/s** at `--spec-k 0` (18.02 before), read wait 21.0 ms per reply token (22.5). `--spec-k 3` is worse, 17.3: misses fall 9.5 → 7.7, but reads rise 16.6 → 21.4 and GPU wait 31.2 → 33.2 ms. The session has few misses (9.2 per token, 5.8 probe reads), so guesses rarely delay demand there; the contention the queue removes is a `long1200`-sized problem. Keep `--spec-k 0` with the probe.
   - **So the session's read wait looks like lead time, not contention:** about 21 ms per reply token (Engram rows included) for 9.5 misses, at about 1.5 ms per record alone, suggests most misses still start only when their layer routes. Not yet measured directly. The ghost pass (item 2) is what would start them sooner.
4. **Split a lone record into parallel reads: no gain.** One record whole lands in 1.53 ms; split into 2–37 chunks it takes 1.58–2.24 ms (`dsn_pread`, item 3). This agrees with the reference's `IO_SPLIT` sweep.
5. **A larger cache past the 100 GiB slowdown:** the cache as an `MTLHeap` with placement buffers, or a residency set, so Metal keeps only the slots in use resident; and stream the draft experts through the cache instead of pinning 4.8 GB. Then size the cache from the device's working set, minus the resident set and a margin, instead of a fixed 95 GiB.
6. **GPU trims: measured; little room found** ([log](logs/gpu-trims-20261110.txt)). A cached step is 32.8 ms with the GPU busy 31.8. `DSN_DUP=kernel` runs a kernel twice, which times it in the stream; the isolated `--profile` overstates small kernels by about 4.6 us each. By that measure the small kernels together cost about 3 ms per token, `attn_core` 3.35 ms, and the rest is the big matvecs and experts, which run near bandwidth (about 11.8 GB per token, about 21 ms at 550 GB/s). Tried, all bit-identical: committing command buffers more or less often (no effect); `moe_sum` reading the shared expert's bf16 output, which drops a conversion kernel (kept, no measurable change); `hc_pre`, the norm and `act_quant` fused into one kernel, 160 fewer dispatches per token (no measurable change; reverted, since it made `attention()` depend on its caller); three `attn_core` variants (loads ahead in either phase, one head per threadgroup), all slower. **Attention's core on the M5's matrix units** (on by default; `--attn-core` for the old kernel; [log](logs/attn-mma-20261110.txt)): the 64 query heads share one key per position, so scores and output are matrix products. Three kernels in metal/nax.metal replace `attn_core`: 1.4 ms per token instead of 3.4, the cached step 31.5 ms instead of 32.9, session replies 19.09 tok/s instead of 18.6 (+2.6%). Equal to `attn_core` to rounding: KL 0.023 on `long1200`, NLL 1.2386 against 1.2397, session reply NLL 0.22581 against 0.22568; within dsnative still bit-identical across decoding, batches with trims, prefill and the probe when on in all. On by default since 2026-11-10, so the reference hashes on the Mac were regenerated with it (the old ones kept as `*-attncore*`).
7. **A second drive: the mirror is built, +9% on the session's replies exact (+7% no-wait), +13% on `long1200`.** A Samsung 990 PRO 2 TB in a DM9002QN enclosure (USB4 v2, 80 Gb/s link, PCIe 4.0 x4 to the drive), mounted at `/Volumes/TB5` (APFS). A full copy of the experts is at `/Volumes/TB5/dsv41-mac/experts` (274 GB, `L00`–`L39` and `M0`–`M2`; `cp` wrote it in 107 s, about 2.7 GB/s). `dsn_pread` on that copy ([log](logs/pread-tb5-20261112.jsonl), 12 rounds; dsserve was loaded but idle, and it reads only the internal drive):
   - **Throughput is flat at 5.8–6.3 GB/s,** whatever the record count, chunk size or worker count: about 45% of the internal drive's 13–14 GB/s. One whole record lands in 3.07 ms (1.53 internal); 16 at once take 49 ms (22).
   - **Demand-first still works:** demand reads land as if alone (4.2 ms for 1, 7.2 for 2, 13.0 for 4), at about twice the internal drive's times.
   - **Both drives at once** (`dsn_pread ~/models/dsv41-mac /Volumes/TB5/dsv41-mac`, [log](logs/pread-two-drives-20261112.jsonl), 20 rounds; dsserve again loaded but idle). Each drive has its own queue and 8 workers, 1 MiB chunks. The internal drive alone matched 2026-11-10 (13.7 GB/s at 8 records against 13.8).
   - **Striping:** a record's last fraction S of bytes comes from the TB5 drive. At S = 0.30, the drives together give **19.7 GB/s** at 16 records (14.0 alone, +41%), and records land sooner at every depth: 1 record in 1.45 ms (1.76 alone), 4 in 4.17 (5.71), 16 in 15.3 (21.6). S = 0.35 lands a lone record fastest (1.30 ms) but loses throughput past 2 records; 0.40 is worse throughout. So the TB5 drive should take about 30%.
   - **Striped with demand first** (guesses queued 1 ms before demand), demand records land 21–23% sooner once 2 or more wait: 2 in 2.54 ms (3.24 on one drive), 4 in 4.52 (5.88). A lone demand record barely moves (1.54–2.0 against 1.9). Guesses land 20–30% sooner too.
   - **The guess lane** (guesses on the TB5 drive, demand on the internal one) cuts demand times by only 3–13%, since demand-first already keeps guesses out of the way, and guesses then take 1.3–1.9 times as long. Not worth building.
   - **Built: the mirror** ([src/readq.c](src/readq.c), [log](logs/mirror-20261112.txt)). `dsn_run --mirror DIR [--mirror-share 0.3]`: each record's first 70% comes from the internal drive and the rest from the copy on the TB5 drive, each drive with its own queue and 8 workers. The copy matched byte for byte (`cmp`, 43 files). Outputs stay bit-identical: `long1200` 0 of 1,200 hashes differ from the exact reference; the session 0 of 5,859 between runs with and without the mirror.
   - **`long1200`** (`--probe-prefetch --spec-k 0`): **17.75 tok/s** against 15.6 (+13%); read wait 28.0 → 19.3 ms per token, and waits on reads already in flight 9.8 → 4.8 ms. Shares: 0.20 gives 17.18, 0.30 gives 17.75, 0.35 gives 17.43; 512 KiB chunks at 0.30 give 17.81, within noise.
   - **The session** (exact, `--probe-prefetch --spec-k 0`): replies **21.36 tok/s** against 19.53 (+9.4%), read wait 20.8 → 14.9 ms per token; prompt turns 71.4 tok/s against 65.5 (+9%); the whole session 389 s against 425 (−8.5%). The mirror served 802 of 2,651 GB.
   - **The no-wait mode** as `deepseek-flash-native-fast` serves it (`--nowait renorm --nowait-mass 0.85`; [log](logs/mirror-nowait-20261112.txt)): session replies **24.92 tok/s** against 23.30 (+7%), read wait 14.1 → 9.6 ms per token, prompt turns 70.9 against 65.7, the whole session 351 s against 377. `long1200`: 21.21 tok/s against 19.04 (+11%). Quality holds: KL from the exact logits on `long1200` 0.0345 against 0.0373, session NLL 0.2299 against 0.2293 (no-wait depends on read timing, so these move a little between runs). Left-out experts barely change (14.6 against 14.7 per token on `long1200`): faster reads land more of what would have been waited for, not of what is left out.
   - **Wired, not on:** `dsserve.py --native-mirror DIR` passes it through `dsn_open`, but macOS privacy controls (TCC) deny the TB5 drive to servers m5ctl's LaunchDaemon starts ("Operation not permitted"), so the m5ctl entries run without it. Needs the owner to grant access in System Settings ([docs/serving.md](docs/serving.md#running-it)).
   - **Next:**
     - Make the engine check the mirror's contents, not just sizes: for example a hash of each file's first and last records, compared at open.
     - A copy that goes stale would corrupt outputs silently. Keep the mirror read-only, and recheck it with `cmp` whenever the build's experts change.
8. **DSpark at 90 GiB, and its adaptive switch** to plain decoding; acceptance on more prompts; sampling (milestone 7, step 6).

Not worth more time: eviction policy (at most 6% fewer misses in simulation), wider next-layer guessing without 3.


### A realistic session

`dsn_run --from-scratch --session` runs the agent session as a server would: each prompt turn (the first prompt and each tool result) prefilled in one call, each reply decoded token by token ([log](logs/session-realistic-20261110.txt)). Against the reference runtime's trace of the same session (2026-11-01: that day's settings, a 90 GB cache, bounded replay in prefill):

| | Prompt turns (8,252 tokens) | Reply turns (5,847 tokens) | Session |
|---|---:|---:|---:|
| Reference | 102 s (81 tok/s) | 571 s (10.2 tok/s) | 673 s |
| dsnative, exact | 183 s (45 tok/s) | 309 s (18.9 tok/s) | **493 s** (−27%) |
| dsnative, no-wait keeping 85% | 183 s | 266 s (22.0 tok/s) | **449 s** (−33%) |
| dsnative as the library runs it, 2026-11-11 (fast prefill that reads less) | 93 s (89 tok/s) | 299 s (19.5 tok/s) | **392 s** (−42%) |
| The same at the day's end (spans, attention in blocks of 32 rows) | 86 s (96 tok/s) | 300 s (19.5 tok/s) | **386 s** (−43%) |

- **The last row** ([log](logs/prefill-reads-20261111.txt)): prefill through the matmul kernels with read-ahead took 151.6 s; reading less (milestone 8) brought it to 92.6 s. Decoding went from 310.2 to 299.3 s, since a prefill no longer evicts what decoding was using. Reply NLL 0.22873, unchanged.
- **Large tool results now prefill at 103–118 tok/s,** the reference's speed with bounded replay (110–125), and without it. They are GPU-bound: the 1,731-token turn takes 14.7 s, 10.5 s of it GPU and 1.6 s waiting on reads.
- **Decoding is 76% of the session again.** Replies right after a tool result still start slow (15–18 tok/s against 19.5–21.5 for the long ones): new text needs new experts.

### Lossy, optional

- **The no-wait mode** (below): keeping 85% of the weight gives 22.3 tok/s at +0.4% reply NLL, 80% 23.7 at +1.3%, 70% 24.2 at +1.9% (with attention on the matrix units). Next: the scoring sets.
- **Both lossy options on the current tree, and in serving** ([log](logs/lossy-serving-20261111.txt)). On the session slice (exact: prefill 37.2 s, decoding 19.8 tok/s, NLL 0.17463):
  - **No-wait keeping 85%: decoding 23.3 tok/s (+17%) at +0.07% NLL;** the long reply runs at 25.4 tok/s. The better trade by far.
  - **Bounded replay** (`--prefill-keep 140`, as DeepSeek serves): prefill 30.8 s (−17%) at +2.1% NLL. With exact prefill now fast, it saves 5% of the slice.
  - dsserve takes them as `--native-nowait-mass 0.85` and `--native-prefill-keep 140` (`dsn_set_lossy`), both off by default.
- **Tried and dropped, 2026-11-11** ([log](logs/lossy-experiments-20261111.txt), with the code as a patch beside it):
  - **Dense weights at 4 bits,** emulated by rounding every mxfp8 projection to mxfp4's values at load: KL 0.094 and NLL +2.6% on `long1200`, for at most 12% (5.5 ms of GPU per token). The no-wait mode at 70% costs the same for 27%.
  - **A grace period for the no-wait mode** (wait up to 300 µs for a left-out expert's read, the "deadline" idea): 0.4 of 15 left-out experts per token landed in time, and it ran 3% slower. A left-out read is a whole record away.
- **Better lossy policies to try:** replace a skipped expert with its mean output over a trace (about 160 MB for all); let only insensitive layers skip, from a per-layer sensitivity measurement; a low-rank sketch of every expert (rank 8 is about 3.8 GB for all, kept in memory) or a low-bit copy on the SSD (needs a converter step; the draft experts' affine kernels would serve).

### Other

- **Score quality on the scoring sets** (`smoke/score_official.py`'s General 100 and Long 9) once each case's prompt can be prefilled: by the batched forward in chunks, or from a reference dump of each prompt.
- **Compare against the patched reference runtime** on the same tokens, or on free generation.
- **Prefill** in larger chunks, needing matmul kernels (milestone 8).

### The no-wait mode

- **The no-wait mode: built, choose a policy.** An optional, lossy switch (`dsn_engine_opts.nowait`, `dsn_run --nowait drop|renorm|substitute [--nowait-max N] [--nowait-mass F]`). Per token and layer, missing experts are sorted by routing weight and the lightest are left out, at most `nowait_max` and while the kept experts carry at least `nowait_mass` of the weight; the rest are waited for. Every missing expert is still read, for later tokens. A left-out place is dropped, renormalized (the router's weighting over the kept experts), or substituted with the router's next choice that's ready. Off, decoding is unchanged (identical at all 152 steps of `decode160`). Sweep at 95 GiB ([log](logs/nowait-sweep-20261110.jsonl)): quality as top-token agreement with the reference on `long1200` (exact 1,141, the noise run 1,138); speed on the session benchmark's replies (exact 17.4 tok/s):

  | Policy | `long1200` agreement | Session replies, tok/s | Same top token as exact, session | Experts left out per token, session |
  |---|---:|---:|---:|---:|
  | Exact (waits) | 1,141 | 17.4 | | 0 |
  | renorm, at most 1 | 1,114 | 20.7 | 98.8% | 11.4 |
  | renorm, kept weight ≥ 70% | 1,107 | 22.0 | 98.7% | 12.7 |
  | drop, at most 2 | 1,093 | 22.4 | 98.6% | 13.7 |
  | substitute, at most 2 | 1,087 | 21.9 | 98.7% | 13.6 |
  | renorm, at most 2 | 1,079 | 21.1 | 98.6% | 14.0 |
  | renorm, never wait | 1,058 | 23.2 | 98.1% | 14.8 |

  - **Every policy costs measurable quality:** even the mildest loses 27 agreements in 1,200, about nine times the noise run's gap. They reach 20.7–23.2 tok/s, the project's target range.
  - **The weight-share policy is the best trade so far:** about as fast as dropping two, with less loss. Substituting doesn't beat dropping, and renormalizing does slightly worse than dropping at two.
  - **Left-out experts still get read,** so the SSD stays busy, and reads that queue up delay the next step's Engram rows: from a cold cache, read wait stayed at 32 ms per token with nothing waited for.
  - **Finer quality** ([log](logs/nowait-quality-20261110.jsonl)). `dsn_run` now prints each step's NLL of the text's next token, and with `--save-logits`/`--compare-logits` each step's KL from a saved exact run. On `long1200` against the exact run (exact NLL 1.2397), and reply-token NLL on the session (exact 0.2254, 17.1 tok/s):

    | Policy | `long1200` KL mean | KL max | Top token as exact | NLL | Session reply NLL | Session reply tok/s |
    |---|---:|---:|---:|---:|---:|---:|
    | keep ≥ 85% of the weight | 0.035 | 1.19 | 1,124 / 1,200 | 1.208 | | |
    | keep ≥ 70% of the weight | 0.080 | 3.25 | 1,104 | 1.267 | 0.2292 (+1.7%) | 22.3 |
    | renorm, at most 1 | 0.081 | 9.70 | 1,100 | 1.274 | 0.2298 (+2.0%) | 21.0 |
    | drop, at most 2 | 0.103 | 4.76 | 1,085 | 1.271 | | |
    | substitute, at most 2 | 0.104 | 8.00 | 1,101 | 1.273 | | |
    | renorm, at most 2 | 0.131 | 8.35 | 1,075 | 1.287 | | |
    | never wait | 0.161 | 7.19 | 1,065 | 1.295 | 0.2509 (+11%) | 23.6 |

    - **Keeping 70% of the weight costs +0.004 NLL on real agent replies, for +30% speed.** For scale, [QUALITY.md](../QUALITY.md) treated build changes of 0.01–0.02 NLL as meaningful; its smallest reported gain was 0.008 ± 0.004. Never waiting costs ten times as much.
    - **Weight-share policies beat count-based ones** on every measure, especially the worst cases (KL max 1–3 against 5–10).
    - Keeping 85% has KL near the reference's own noise floor (0.03–0.06 on these dumps), but is the slowest policy. Its NLL on `long1200` came out *below* exact (1.208 against 1.240), which a lossy policy shouldn't do systematically; treat as noise on one dump until other text confirms it.
    - Next: the scoring sets on the best two or three (once prompts can be prefilled), and the policies in "Lossy, optional" above.
  - **On the current tree** (read queue, chained probe; [log](logs/nowait-session-20261110b.txt)). Session replies, `--nowait renorm --nowait-mass M`, default `--spec-k 3`; `session_bench.py` now prints each kind's NLL:

    | Policy | Reply tok/s | Reply NLL | vs exact | Skipped per token | Read wait, ms |
    |---|---:|---:|---:|---:|---:|
    | Exact, `--probe-prefetch --spec-k 0` | 18.6 | 0.22568 | | 0 | 17–21 |
    | keep ≥ 85% | **20.7** | **0.22615** | **+0.2%** | 8.2 | 13.5 |
    | keep ≥ 80% | 22.0 | 0.22824 | +1.1% | 10.9 | 10.7 |
    | keep ≥ 70% | 24.3 | 0.23056 | +2.2% | 12.8 | 6.7 |
    | keep ≥ 70%, `--probe-prefetch --spec-k 0` | 24.4 | 0.23124 | +2.5% | 12.8 | 7.0 |

    - **Every policy got faster with the read queue:** 70% went from 22.3 to 24.3 tok/s. Keeping 85% now reaches the target range at +0.0005 NLL, about the size of the gap between two exact runs' figures measured differently (0.2254 against 0.2257).
    - **The probe now works in no-wait mode** (a layer that waits probes the next layers, as in exact mode), but **doesn't stack:** +0.5% speed, within noise. No-wait already cuts read wait to 7–13 ms; GPU wait, about 32 ms per token, is the rest. So for lossy decoding the lever is GPU time (item 6), not lead time.
    - **Suggested policies:** keep ≥ 85% when quality comes first, 70% for speed. Still off by default. Confirm on the scoring sets once prompts can be prefilled.
  - **Again with attention on the matrix units** (same log, end). Exact: 19.09 tok/s, reply NLL 0.22581.

    | Policy | Reply tok/s | Reply NLL | vs exact | Before (attn_core) |
    |---|---:|---:|---:|---:|
    | keep ≥ 85% | **22.3** | 0.22672 | +0.4% | 20.7, +0.2% |
    | keep ≥ 80% | 23.7 | 0.22882 | +1.3% | 22.0, +1.1% |
    | keep ≥ 70% | 24.2 | 0.23008 | +1.9% | 24.3, +2.2% |

    - The milder policies gained 8%: they still wait for some reads, and the GPU time saved shows. At 70% the reads left are the limit, so it didn't move.
### Milestones

7. **DSpark** ([ARCHITECTURE.md](ARCHITECTURE.md#speculative-decoding), [reference notes](docs/dspark-reference.md)), in steps, each with its check:
   1. **Multi-row kernels, bit-identical to one row:** dense mxfp8 matvecs and the head reading weights once for L rows; the routed experts grouped by expert over the batch's union; the per-row ops (norms, fake-quant, RoPE, hc, router) over L rows. Check: each row equals the single-row kernel's output exactly.
      - **Dense mxfp8: done.** `qmv_rows{2..8}_fast_mxfp8_bf16` runs MLX's own `qdot` once per row on each weight slice, with M fixed at compile time so the per-row arrays stay in registers. [src/dsn_batch_test.c](src/dsn_batch_test.c) checks it on layer 20's projections against one-row dispatches: identical in all 72 cases ([log](logs/batch-dense-L20-20261109.jsonl)). Six rows cost about twice one row (`wq_b` 0.095 ms against 0.047); the single-row kernel over a grid of 6 rows takes 0.192. Only `wkv` (512 outputs) is faster as a grid, since the rows kernel then has too few threadgroups: use the rows kernel from 1,024 outputs up.
      - An earlier rows kernel with M chosen at run time was also exact, but slower than one row even at M = 1: its per-row arrays, indexed at run time, left the registers.
      - **The expert sum's order no longer depends on the cache.** Experts run hits first, so `moe_sum` used to add them in an order set by what was cached. It now adds them in the router's order (`moe_at` maps each to the row it ran as). Decoding `decode160` at 95 and at 2 GiB now gives identical logits at all 152 steps; the layer checks are unchanged.
      - The routed experts already compute each (row, expert) pair on its own, and the head is a dense matvec, so both batch as a grid of pairs or rows. The per-row ops run once per row (a dispatch costs about 1.1 µs).
   2. **The batched forward,** as phases per layer, so the weight-heavy matvecs see all rows at once while state updates stay in token order:
      - all rows: Engram, hc mix, `hc_pre`, norm; batched `wq_a`/`wkv`, `wq_b`, the indexer's `wq_b`;
      - row by row: RoPE, the new kv row into the ring's new-row area (slot `window + i`), the compressor (tails pool in order), the indexer keys, the indexer's top-k for row i, and attention, where row i's window includes batch rows 0..i;
      - all rows: `wo_a`, `wo_b`, `hc_post`, the ffn's hc and norm, the routers, then one routing mark; the shared expert batched; the routed experts as one set of (row, slot) pairs over the batch's union; `moe_sum` per row;
      - then the new rows go into the ring slots, and the head runs on every row.
      Working buffers get a row dimension (up to 8); `dsn_engine_step` becomes the forward with one row, so decoding keeps one code path.
      - **Done:** `dsn_engine_forward(e, tokens, L, logits)`, with L up to 8, built as above. Values the CPU writes while encoding (window keys, group positions, expert pairs) get a slot per layer and row, since the GPU may not have run the previous row yet; the shared top-k and candidate mask become per row; the ring has room for 8 new rows. `dsn_run --batch N` feeds a dump's tokens N at a time and prints a hash of each step's logits.
      - **Bit-identical:** on `decode160` (152 steps) at batch sizes 2, 3, 6 and 8, and on `decode700p600` (100 steps, past 512 compressed positions) at 4 and 6, every step's logits hash equals decoding one token at a time. One-row forwards equal the decoder before the change. Later steps depend on the state each forward leaves, so the state matches too.
      - **Cached cost per token** on `decode700p600`, 48 replayed tokens ([log](logs/batch-replay-decode700p600-20261109.txt)): 33.5 ms at 1 row, 24.9 at 2, 22.5 at 3, 20.9 at 4, 19.7 at 6, 19.2 at 8. A verify batch of 4 costs about 84 ms, against 134 for its tokens one at a time. The per-row loops of small kernels (hc, routers, the core) are the next thing to give a row dimension, if the batch cost matters.
   2. **A batched forward** of L ≤ 8 tokens with every state update (window rings, compressor rows and tails, indexer keys, Engram history). Check: logits and state identical to L calls of `dsn_engine_step`.
   3. **Trim: done.** `dsn_engine_trim(e, keep)` keeps the first `keep` rows of the last forward, as after a partial accept (the reference's `trim_state`). A forward of more than one row saves each window slot it overwrites, after its new rows in the ring, with the slot's position; each source layer's compressor records its counts as each row finds them, and saves its tail at the start of each row that has one, since a later row can overwrite it. Trim puts back the dropped rows' slots and the compressor counts and tail, and cuts the position and Engram history. `dsn_run --batch N --trim` makes every forward keep a pseudo-random 1..N rows and feeds the rest again: on `decode160` at 3, 6 and 8, and on `decode700p600` at 3, 6 and 8, every step's logits hash equals decoding one token at a time (on `decode700p600` at 6: 30 forwards, keeping 1 to 6 rows).
   4. **The draft layers:** affine 2/2/3-bit expert kernels (128 experts, top 3), `main_proj` from layers 37–39's inputs, the per-stage windows seeded with hidden states, the Markov and confidence heads. Check: against a reference dump of a draft block.
      - **Reference drafts dumped.** `dump_reference.py --draft-steps` seeds the draft windows at every position (saved in the state as `M{j}.state.ring_kv/pos`) and after each listed step saves a greedy draft into `draft{S}/`: the windows before it, the hidden state, `main_x`, each stage's output streams and pre mix, `h`, the head's logits, the logits with the Markov bias, the confidences and the tokens. The call matches the reference's loop: `draft(t, hidden at b, b)`, with the window holding the positions before b. `~/dsnative-ref/draft230` on the Mac: prefill 200, drafts after 10 steps. The first draft token equals the full model's own choice in 6 of 10, and several drafts match it for 3 tokens.
      - The hidden state is each of layers 37–39's input (after Engram), averaged over the 4 hc streams in MLX's `mean`, joined into [3 × 5120].
      - **Done in the engine.** The forward saves each row's hidden state (`hc_mean_bf16`). `dsn_engine_seed(e, row0, n)` seeds the draft windows with the last forward's rows; `dsn_engine_draft(e, token, row, ...)` runs the three stages on the 5-row block, the draft norm and the head, then picks the tokens one by one with the Markov head and computes the confidences on the CPU. Stage j's weights are layer `n_layers + j` (`dfile`); at the first draft they load resident, and so do all 384 draft experts (4.8 GB, one slab), so a draft never waits on the SSD. The expert kernels are the affine ones above.
      - **Checked** with [src/dsn_draft_test.c](src/dsn_draft_test.c) on `draft230`'s 10 drafts ([log](logs/draft-test-draft230-20261109.jsonl)). From the reference's own hidden state and windows: the hidden state and `main_x` are bit-identical, and **all 50 draft tokens equal the reference's**, with confidences within 0.03 and each row's logits within KL 0.035. From the engine's own decoded state, 42 of 50 match, since 40 layers of noise-level drift change the hidden state slightly.
      - **Not bit-exact after the first stage:** stage 0's output already differs in 68% of values by small amounts (0.34 at most, of 21.8), growing through stages 1 and 2. Likely summation orders: the reference's MoE for 5 rows scatter-adds its experts in groups, and its attention gathers 133 keys. Drafts only propose tokens and the full model checks every one, so this can change acceptance, never output. Not traced further.
   5. **The round: done.** [src/dsn_gen.c](src/dsn_gen.c) generates greedily from a dump's state, plain or with DSpark (`--dspark`), timing only the tokens after `--warmup`. A round follows the reference's loop: draft 5 tokens; keep the longest prefix whose running product of confidences stays at or above the threshold; verify the token and that prefix in one forward; accept up to the first draft that differs from the full model's argmax; trim to the accepted rows and seed all but the last into the draft windows.
      - **Lossless:** every DSpark run gave exactly plain decoding's tokens (150 and 600 tokens, thresholds 0.1 to 0.5).
      - **Measured** ([log](logs/dspark-generate-20261109.jsonl)), an 80 GiB expert cache (DSpark adds its 4.8 GB of draft experts), 600 tokens with the first 200 or 300 untimed:

        | Prompt | Mode | tok/s | Tokens per round | Accepted | Draft | Verify |
        |---|---|---:|---:|---:|---:|---:|
        | `tagrle-codec`'s first turn (1,794 tokens): a real agent reply | plain | 15.75 | | | | |
        | | DSpark, 0.5 | 16.17 | 2.38 | 72.5% | 9.1 ms | 137 ms |
        | | DSpark, 0.3 | 16.51 | 2.96 | 70.7% | 9.1 ms | 169 ms |
        | `draft230`'s cut-off prompt: greedy decoding falls into a loop (8 distinct tokens in 300) | plain | 25.7 | | | | |
        | | DSpark, 0.5 | 39.1 | 5.60 | 96.8% | 9.1 ms | 132 ms |

      - **On real text DSpark gains only 3–5%.** A round of about 2.4 tokens costs 146 ms, about 61 ms per token against plain's 63.5. Acceptance is low on this agent text (72%, against the reference's 87–93% on its tests), and a verify batch reads each row's new experts. The reference gained 1.5× from DSpark because its single-token path was slow; dsnative's is fast, so there is less to win. When the text is easy (the loop), it reaches 39 tok/s.
      - **Profile** (`dsn_gen` now sums each forward's read wait, GPU-busy time and misses by batch size; threshold 0.3; [log](logs/dspark-profile-20261109.jsonl)):

        | Rows per forward | Calls | ms per call | Read wait | GPU busy | Misses | ms per row | Misses per row |
        |---:|---:|---:|---:|---:|---:|---:|---:|
        | 1, plain decoding | 400 | 63.3 | 32.1 | 33.7 | 15.2 | 63.3 | 15.2 |
        | 2 | 15 | 113.0 | 70.9 | 50.4 | 38.9 | 56.5 | 19.4 |
        | 3 | 46 | 143.9 | 88.7 | 68.4 | 52.4 | 48.0 | 17.5 |
        | 4 | 38 | 168.7 | 103.3 | 85.3 | 63.3 | 42.2 | 15.8 |
        | 5 | 21 | 220.3 | 144.7 | 102.2 | 91.3 | 44.1 | 18.3 |
        | 6 | 14 | 245.6 | 156.2 | 120.5 | 99.0 | 40.9 | 16.5 |

        (Read wait and GPU time overlap, so they sum to more than the call.)
      - **A verify batch doesn't cut reads per token:** 16–19 misses per row, against 15.2 decoding alone. Neighboring tokens share experts, but plain decoding already gets that sharing from the cache, so the union saves nothing more. The reads are SSD-bound: 99 misses in 156 ms is about 12 GB/s.
      - **It cuts compute per token,** from 33.7 ms to 20–25 ms per row of 3–6. Per accepted token, a round costs (9 + 169) / 2.96 ≈ 60 ms against 63 alone: the compute saved per row is mostly spent on rejected rows (29% of checked drafts) and the 9 ms draft. Even with every draft accepted, about 32 ms per token of reads would remain.
      - So on this machine DSpark is worth a few percent on agent text and a lot on easy text; the reads are the lever for both. Its adaptive switch to plain decoding and sampling (step 6) remain to do.
   6. **Sampling:** rejection sampling for temperature > 0.
8. **Prefill: phase A built, exact** ([docs/prefill.md](docs/prefill.md), [log](logs/prefill-phaseA-20261110.txt)). `dsn_engine_prefill` runs up to 1,024 tokens layer by layer from today's kernels plus `gather_rows4` (4 rows per expert weight read), bit-identical to decoding them one at a time (`long1200` with 1,024 prefilled: 0 of 1,200 hashes differ). 41 tok/s from a cold cache, against about 15 token by token: GPU 15.1 s, reads 5.7 s, per-block syncs about 4.5 s. Bounded replay (`keep`) is built but lossy (KL 0.023 on the steps after; 165 of 176 same top token), so it is off by default. A session's turns need 15–63 GB of expert reads each ([log](logs/prefill-union-20261110.txt)). Pipelining the blocks gained nothing (the fronts and the MoE are GPU-bound on per-row kernels); first matmul kernels (`qmm`, `gather_qmm`) are 4x faster on dense weights at 512 rows but not yet on experts, so `--prefill-fast` (KL 0.025) is off; on the M5's matrix units (metal/nax.metal) it takes 22.6 s for 1,024 tokens against 24.9 exact. With attention's projections over all rows too ([log](logs/prefill-split-20261111.txt)), the realistic session's prefill takes 163.6 s against 183.2 exact (KL 0.021, same reply NLL). Reading the next layer's guessed experts ahead (`--prefill-ahead`, exact, on in the library; [log](logs/prefill-ahead-20261111.txt)) brings it to 151.6 s; big turns still wait on reads about 43% of the time. The library (`dsnative.c`) prefills fast by default.
   - **Prefill read far more than it needed; fixed, exact** ([log](logs/prefill-reads-20261111.txt)). The 1,731-token turn read 302 GB, with the drive busy 85% of its 25.7 s; its distinct experts are 141 GB. A prompt went in 1,024-row chunks, each scanning all 40 layers, and one chunk's layers read more records than the cache holds, so the next chunk found nothing. Four changes, each leaving outputs identical (an exact 1,024-token prefill of `long1200`: 0 of 1,200 hashes differ):
     - **2,048-row chunks** (`DSN_PF_ROWS`, up to 4,096; about 0.56 MB of buffers per row): that turn takes 16.5 s and reads 165 GB.
     - **Read ahead only what 3 rows guessed** (`DSN_PF_VOTES`): over 1,700 rows the guesses name nearly all 384 experts of the next layer; at 3 votes 92% of the guesses read are used. 16.2 s, 156 GB.
     - **Prefill's records stay cold** (`DSN_PF_COLD=0` turns it off): after each layer's MoE, the records it read go to the cold end of the cache, so the next layers' reads replace them and not what decoding used. 14.7 s, 98 GB, and the replies after a prompt read less.
     - **A claim takes an empty slot before any record.** Without it, cold records made the reply after a cold-start prompt slower.
   - **Long prompts: each layer over the whole prompt** (a span of up to 8,192 rows, `DSN_PF_SPAN`, in 2,048-row chunks; same log). Before, every chunk went through all 40 layers and read its experts again. The first 6,144 tokens of `long20k` from a cold cache: 52.3 s (117 tok/s) and 267 GB read, against 62.4 s and 556 GB. Exact: 1,024 tokens in four chunks of 256 match decoding at all 1,200 steps. The GPU now sets the pace, 6.0 ms per token.
   - **Attention's core for a block's 8 rows in one dispatch** (the three matrix-unit kernels take rows as a grid dimension; same log): a row alone left most of the GPU idle. The 6,144-token cold prefill takes 44.3 s (139 tok/s), GPU 28.8 s against 36.9. Bit-identical in decoding, batches with trims and exact prefill.
   - **Blocks of 32 rows** when attention's projections run outside the block (`prefill_fast`): fewer, fuller dispatches and a quarter of the sync points. The 6,144-token cold prefill takes 40.9 s (150 tok/s); the session's 1,731-token turn 12.2 s (142 tok/s). The slice's logits are identical to the 8-row-block run.
   - On the session slice prefill went from 64.5 to 39.9 s. Bounded replay on the old tree gave 43.1 s at +1.0% reply NLL; it should stack with these, untested.
   - **Where prefill's GPU time goes now** (same log; 8.2 ms per token with each dispatch timed alone): attention's core 2.0, row by row; attention's output projections 1.5; the routed experts 1.2; Engram's projection 0.7, one 157 MB matvec per row; the rest under 0.6 each. Next: Engram's projection as a matmul over rows, then the core over a block of queries.
9. **Serving: first version works** ([docs/serving.md](docs/serving.md)). **The served engine ran about 40% slower than `dsn_run`, because of the Python binary's SDK; fixed with a host program** ([log](logs/serving-host-20261111.txt)). The venv's python is linked against macOS SDK 15.5, and Metal work from such a process runs slower. `run-server.sh` now starts the same interpreter from `server/pyhost.c`, built on the Mac: over HTTP a 10,108-token round prefills at 138 tok/s against 81. Open:
   - **launchd's priority: fixed** on 2026-11-11 with `ProcessType` `Interactive` in m5ctl's LaunchDaemon plist. The server's threads run at 31–37 where they ran at 20, and a 9,908-token prompt over HTTP prefills at 140 tok/s against 123. Decoding under the new priority isn't measured yet.
   - Whether the reference runtime's MLX measurements, all made under that Python, were slowed the same way.
   - **Two engines at once panicked the Mac** (2026-11-11): a model load through m5ctl overlapped a server started by hand. m5ctl's own budget check is sound, but a start by hand passes no check. `run-server.sh` now refuses to start while another engine runs or llmster holds a model (`DSSERVE_ALLOW_OTHERS=1` skips it). `dsn_run` and the other tools have no such guard: check `m5ctl status` first.
   - **m5ctl has a second native entry,** `deepseek-flash-native-fast`: the same server with `--native-nowait-mass 0.85`. Over HTTP a repeated short request decoded at 22.8 tok/s. In this mode two identical greedy requests can differ (197 and 208 tokens in that test), since what is left out depends on what the cache holds.
   - The reference runs now live in `~/dsnative-ref/runs` on the Mac, not `/tmp`, which a reboot clears.

   Earlier notes: `libdsnative.dylib` (src/dsnative.h) behind `NativeLLM` (server/native_llm.py), the reference engine's interface with its own sampling and grammars: `run-server.sh --engine native --native ~/dsnative --cache-gb 95` answered a chat request over HTTP inside the sandbox. `dsn_engine_reset` starts an empty sequence; prefilling a dump's prompt from empty agrees with the reference as well as its saved state does (`decode160` 142 of 152, `long1200` 1,138 of 1,200; KL 0.025–0.035 against the saved-state run), and the agent session from empty (1,794-token prefill, 42 s cold) gives reply NLL 0.2246 against 0.2257, the same top token at 98.9% of steps. Now under m5ctl as `deepseek-flash-native`, reached by OpenCode through m5relay. Context: 131,072 tokens, prompt and reply together, with the candidate blocks' own top-k ([log](logs/long-context-20261111.txt)). The indexer's score runs on the matrix units (`index_score_mma`, with `attn_mma`; [log](logs/index-mma-20261111.txt)): at 20K tokens of context 0.13 ms per token against 2.04, a cached step 31.8 ms against 33.7, and identical logits on `long20k` and `decode700p600` (KL 0 against the exact kernel). Without the matrix units, `index_score_keys` reads each key once, bit-identical to the old kernel, at 1.48 ms. `DSN_INDEX=old|keys|mma` picks one. Missing: DSpark; `index_select`, the next cost that grows with context (0.32 ms per token at 20K).

## Done

- **The GPU slows down when reads make it idle; a filler keeps its clock,** 2026-11-09.
  - **Found from the session benchmark.** With the routing marks (Done, "Kernel fixes"), a cached step takes 33.5 ms, yet the session's GPU-busy time grew with each step's misses: 34.3 ms per token with none, 48.8 with 20 or more. That's about 0.7 ms of extra GPU work per miss, on top of the read.
  - **Reproduced without reads.** An experiment idled the GPU for a set time on every third layer of a cached replay. GPU-busy time landed on three levels, 32.6, about 51.5 and about 70 ms per token, so they look like clock states. Which one depended on the idle pattern, not simply on the gap's length: 500 µs gaps gave the slow states in most runs, and 1,500 µs gaps didn't. Sleeping through the gaps instead of spinning gave the same, so it isn't the CPU's load.
  - **The fix:** while the CPU waits on a read, the GPU runs `gpu_fill`, a tiny kernel, one command buffer at a time, each re-committing from its completion handler until the read lands (`dsn_engine_opts.fill_iters`, `dsn_run --fill`, default 1,000 steps). A first version blocked on each filler before checking the read again, which added about 5 ms of read wait per token; the self-repeating one adds about 2.6.
  - **On the 1,200-token run at 95 GiB: 83.7 → 72.3 ms per token (−14%),** with the same top tokens. The filler lengths tried, 1,000 to 10,000 steps, all gave about the same.
  - **Session benchmark at 95 GiB: replies at 17.4 tok/s** (57.6 ms per token), up from 15.8; **17.9 over the whole run**. GPU-busy time now stays at 33.5–34.8 ms whatever the step's misses. The top token is identical at all 12,305 steps ([summary](logs/session-tagrle-c95-fill-20261109.txt), [run](logs/run-session-tagrle-c95-fill-20261109.jsonl.gz)).
  - The routing marks alone hadn't moved the session (15.8 tok/s): the reads' idle gaps were slowing the GPU by more than the marks saved.

- **Kernel fixes, bit-identical,** 2026-11-09. Cached replay on `decode700p600`, 40 tokens, with GPU-busy time ([profile after](logs/profile-fused-20261109.jsonl)):

  | Change | ms per step | GPU busy |
  |---|---:|---:|
  | Before | 45.4 | 38.7 |
  | `act_quant` with a simdgroup per block (it had one thread per block, 32 serial loads) | 41.7 | 34.8 |
  | Routed w1 and w3 in one dispatch (`gather2_qmv_fast`) | 41.4 | 34.6 |
  | Dense pairs in one dispatch (`qmv2_fast`): the shared expert's w1 and w3, attention's `wq_a` and `wkv` | 41.0 | 34.2 |
  | `attn_core` with 2 heads per threadgroup, each key read once for both | 39.2 | 32.4 |
  | The routing sync waits on a mark after the routers instead of draining the queue; the shared output's bf16-to-f32 copy moves to the GPU | 33.5 | 32.6 |

  - **Session benchmark at 95 GiB: replies at 15.9 tok/s** (63.1 ms per token), up from 14.6; 16.3 over the whole run. The top token is identical at all 12,305 steps ([summary](logs/session-tagrle-c95-kernels-20261109.jsonl), [run](logs/run-session-tagrle-c95-kernels-20261109.jsonl.gz)).
  - **Logits are bit-identical at every dumped step,** and the layer checks are unchanged (attention differs in the same 3 of 40 layers at step 8 of `decode160`, and the same 19 on `decode700p600`).
  - **The matvecs now run near memory bandwidth:** the routed w1+w3 at about 550 GB/s, w2 490, `wq_b`, `wo_a` and `wo_b` 500–525, the paired shared expert 485. Together they're about 24 of the profile's 38.9 ms.
  - `wkv` now writes after `wq_a` in `t1`, at offset `q_lora_rank`, so the two can share a dispatch.
  - **`attn_core`: latency, not traffic.** All 64 heads attend over the same keys, so one head per threadgroup reads each key 64 times. With 4 heads per threadgroup it read a quarter as much and ran no faster (41.4 ms); loading 2–16 keys ahead didn't help either. 2 heads per threadgroup is fastest, and 4 runs short of registers. Every variant kept each head's sums in the same order, so outputs stay bit-identical. The output loop walks 80 keys per thread in sequence; a faster core needs that chain shortened, for example simdgroup matrix ops, which would change the summation order.

- **Wrong guesses leaked cache slots; fixed,** 2026-11-09. A slot's read handle was released only when a layer waited for that expert, and nothing waits for a guess no layer uses. So every wrong guess kept its slot "being read" forever, and the cache shrank as the run went on. Found from a sweep of guesses per layer, where more guesses gave more misses, and inserting guesses cold changed the miss count by exactly zero. Now:
  - A finished read is released, without blocking, whenever a slot is considered (`slot_ready`), for eviction and for the hit test. So a guess that already landed also counts as ready and runs with the first group.
  - Guesses go in cold (least recently used), as in the reference runtime, protected only until the layer they were guessed for has routed.
  - `spec_used` counts a guess only when that layer uses it. The old count included any later hit.

  Session benchmark at 95 GiB, reply tokens ([sweep](logs/guess-sweep-c95-20261109.jsonl), [fixed run](logs/run-session-tagrle-c95-fixed-20261109.jsonl.gz)):

  | Engine | Guesses per layer | tok/s | ms per token | Misses | Reads | Waiting on reads |
  |---|---:|---:|---:|---:|---:|---:|
  | Leaking | 3 | 13.2 | 75.6 | 15.8 | 23.5 | 30.7 ms |
  | Leaking | 4 | 12.1 | 82.9 | 18.2 | 32.2 | 37.9 ms |
  | Leaking | 6 | 6.4 | 156.8 | 32.9 | 82.9 | 100.0 ms |
  | Fixed | 2 | 14.6 | 68.4 | 13.1 | 18.2 | 23.6 ms |
  | **Fixed** | **3** | **14.6** | 68.3 | 11.7 | 20.8 | 23.2 ms |
  | Fixed | 4 | 14.5 | 68.8 | 10.4 | 24.6 | 23.6 ms |
  | Fixed | 6 | 13.1 | 76.2 | 8.3 | 36.2 | 29.6 ms |

  - **14.6 tok/s on reply tokens,** 15.0 over the whole run. The top token is identical at all 12,305 steps in every run, so only the cache changed.
  - **Next-layer guessing is used up.** From 2 to 4 guesses, fewer misses are paid for with more reads, and the wait stays at about 23.5 ms: guesses start about 1 ms before their layer needs them, and a read takes longer. Six read too much. 3 stays the default.
  - All the cache-size and session figures above were measured with the leak, so they understate the cache. The 100 GiB slowdown is about memory and still holds.

- **Cache size: 95 GiB is best,** 2026-11-09. The session benchmark at 95 and 100 GiB, with swap, free pages and the engine's resident memory sampled during the runs ([memory](logs/memory-c100-c95-20261109.txt); summaries `logs/session-tagrle-c{95,100}-20261109.jsonl`, runs `logs/run-session-tagrle-c{95,100}-20261109.jsonl.gz`):

  | Cache | Slots | Reply tok/s | ms per token | Reads | Waiting on reads | Waiting on the GPU | Engine's memory |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 80 GiB | 4,567 | 11.1 | 89.9 | 33.9 | 44.6 ms | 43.5 ms | |
  | 90 GiB | 5,138 | 12.6 | 79.4 | 26.5 | 34.5 ms | 43.1 ms | |
  | **95 GiB** | 5,423 | **13.2** | 75.6 | 23.5 | 30.7 ms | 43.2 ms | 110.7 GiB |
  | 100 GiB | 5,709 | 9.4 | 106.7 | 20.8 | 25.4 ms | 77.9 ms | 115.7 GiB |

  (GPU waits are over the whole run, prompts included.)
  - **At 100 GiB the GPU slows down, though reads keep falling.** The engine held 115.7 GiB, past the GPU's 112 GiB recommended working set, and GPU time went from 43 to 78 ms per token. Swap stayed at 21 MB, so it isn't swapping; Metal evidently pays to keep that much memory resident.
  - **At 95 GiB, misses per reply token (15.8) are close to the cache simulation's 15.0 at 90 GiB,** so the remaining gap to the simulation is small.

- **A 90 GiB cache over two slabs,** 2026-11-09. Metal caps one buffer at 80.6 GiB (`dsn_gpu_max_buffer`), so the cache's slots now span two slabs: slots below `slots0` in the first, the rest in the second. The gather kernel binds both and picks by slot number; its arithmetic is unchanged. Logits on `decode700p600` are identical to the one-slab run. The session benchmark ([summary](logs/session-tagrle-c90-20261109.jsonl), [run](logs/run-session-tagrle-c90-20261109.jsonl.gz)):

  | Reply tokens | ms per token | tok/s | Misses | Reads | Waiting on reads |
  |---|---:|---:|---:|---:|---:|
  | 80 GiB, 4,567 slots | 89.9 | 11.1 | 22.8 | 33.9 | 44.6 ms |
  | 90 GiB, 5,138 slots | 79.4 | 12.6 | 17.9 | 26.5 | 34.5 ms |

  - **13% faster for 12% more slots,** with a fifth fewer reads. The long replies now settle at 18–28 reads per token (69–81 ms).
  - The patched reference runtime decodes plain text at about 11.4 tok/s with 90 GiB, on different tokens.

- **Session benchmark,** 2026-11-09. The tokens of a real agent session, `tagrle-codec` (14,099 tokens: 13 prompt turns, 12 replies), go through the engine, so read figures reflect real use:
  1. `dump_reference.py --trajectory traj-tagrle-codec.json --prefill 0 --tokens 0 --no-decode` builds the tokens as [trace_routes.py](../smoke/trace_routes.py) does, prefills the first turn (1,794 tokens) in the reference, and saves the state and the turns to `~/dsnative-ref/sess-tagrle`.
  2. `dsn_run ... --cache-gib 80 --replay 0` decodes the other 12,305 tokens, about 19 minutes. Tool-result prompts are decoded token by token too, since the engine can't prefill yet.
  3. [tests/session_bench.py](tests/session_bench.py) splits the run by turn kind. Reply tokens are the benchmark.

  Results at 80 GiB ([summary](logs/session-tagrle-c80-20261109.jsonl), [run](logs/run-session-tagrle-c80-20261109.jsonl.gz)):

  | Tokens | Count | ms per token | tok/s | Misses | Reads | Waiting on reads |
  |---|---:|---:|---:|---:|---:|---:|
  | Replies | 5,846 | 89.9 | 11.1 | 22.8 | 33.9 | 44.6 ms |
  | Prompts, decoded | 6,458 | 94.3 | 10.6 | 25.7 | 37.4 | 48.9 ms |

  - **Each reply starts slow and settles.** Short replies right after a tool result read 50–55 records per token (114–128 ms). The two long replies settle at 25–35 reads (77–89 ms).
  - The reference wasn't timed on this run: its prefill path differs, and decoding all 12,305 tokens in it would take about 25 minutes. For reference, the patched runtime decodes plain text at about 11.4 tok/s with 90 GiB.
  - The engine holds 131,072 compressed rows per source layer (128K tokens), and `index_select` picks the candidate blocks' own top 2,048 past 16K tokens ([log](logs/long-context-20261111.txt)).

- **Reads against the reference,** 2026-11-09. `dump_reference.py` now saves the expert store's running counts with each step, and [tests/compare_reads.py](tests/compare_reads.py) compares them with `dsn_run`'s span by span ([log](logs/reads-ref-vs-dsn-20261109.jsonl)). On the long run's 1,200 tokens, both with 80 GiB:

  | | Records read per token | Of which guesses | Waiting on reads |
  |---|---:|---:|---:|
  | Reference runtime | 36–45 | 13–18 | 39–47 ms |
  | dsnative | 41.7 | 13.9 | 48–62 ms |

  - **Both engines read about the same,** so our cache does no worse. The engines count misses differently: the reference counts a guess still being read as a miss, dsnative as a hit. Records read is the fair measure.
  - **The reference splits its 80 GiB:** 4,349 slots for the main layers and 326 for the DSpark layers' smaller records, which plain decoding never uses. dsnative gives all 80 GiB, about 4,560 slots, to the main layers.
  - **dsnative is bound by the SSD.** 41.7 records of 18.8 MB is 784 MB per token, about 75 ms at the 10.5 GB/s measured earlier, out of a 100 ms step. The reference waits less only because its slower compute leaves the reads more time.
  - Misses rise from about 25 to 32 per token over the run instead of falling: this text keeps needing new experts.

- **Steady-state speed,** 2026-11-09. Both engines decoded 1,200 teacher-forced tokens of a longer prompt, after an 8-token prefill, with an 80 GiB expert cache ([spans](logs/long1200-spans-20261109.txt), [run](logs/run-long1200-c80-20261109.jsonl), [checks](logs/topk-checks-20261109.txt)):

  | Engine | ms per token | tok/s | Misses per token | Waiting on reads |
  |---|---:|---:|---:|---:|
  | Reference runtime, no speed patches | 121.9 | 8.21 | | |
  | dsnative | 99.6 | 10.04 | 27.8 | 55.0 ms |

  - **18% faster on the same tokens,** in every 200-token span: 91–107 ms against 118–126.
  - **The cache doesn't warm on this text.** Misses stay at 25–32 per token from start to end, so read waits stay at 48–62 ms. The rest of the step, mostly compute, grows from 42 to 45 ms as the context grows.
  - **Still at the noise floor:** 1,141 of 1,200 top tokens agree, against 1,138 for the reference with one-ULP noise. Both have about 21 steps whose log-sum-exp differs by more than 5. All of them follow token 223, where the logits are very large (log-sum-exp up to 190).
  - `dsn_run`'s step events now carry the running miss count and read wait, so any span can be broken down.
- **The indexer's real top-k,** 2026-11-09. `index_select` in [metal/ops.metal](metal/ops.metal) replaces the path that only worked while every position fit. It picks the best 512 positions in `topk_positions`' total order: higher bf16 score first, then the earlier position on ties. It also picks the best 2,048 candidate blocks. One threadgroup of 1,024 threads runs a radix select over the 16-bit order keys: a histogram of the high byte, then the low byte, finds the threshold and how many ties to take. Ties go earliest first, and picks are written in ascending order. A new dump, `~/dsnative-ref/decode700p600`, prefills 600 tokens so every compressing layer has 300–601 positions ([checks](logs/topk-checks-20261109.txt)):
  - **Chosen positions are identical in all 38 compressing layers.**
  - **Attention output differs in 19 of 40 layers,** against 3 on the short dump, by at most 0.026. All the cases traced were near-ties or the reference's own variation:
    - Layer 6: one value of `qr` sits exactly on a bf16 midpoint (1.31640625), so the norm's last f32 bit decides it, and every `q` value then shifts.
    - Layer 10: the reference's compiled attention core differs from its own uncompiled steps. Ours matches the uncompiled steps exactly.
  - **End to end, at the noise floor:** 99 of 100 top tokens agree over steps 600–699, against 96–100 for three noise seeds. KL at step 699 is 0.25, against 0.08–0.12 for the noise seeds against the reference and up to 0.18 between two seeds. Three dumped steps are too few to say more.
- **6. Expert store,** 2026-11-09. Missing experts are read in parallel on a GCD queue with `F_NOCACHE`, into slots of one LRU slab. Cached experts go first, in a command buffer committed at once, so the GPU computes them while the rest load. The same pre-sync batch runs the next layer's router on this layer's ffn input and picks 3 guesses, whose reads start once this layer's own misses have landed, as in the reference runtime. Measured on the dump's 152 tokens from a cold 48 GiB cache ([no guesses](logs/run-store-k0-20261109.jsonl), [3 guesses](logs/run-store-k3-20261109.jsonl), [reference](logs/reference-cold-decode-20261109.txt)):

  | Engine | ms per token | tok/s | Misses per token | Waiting on reads |
  |---|---:|---:|---:|---:|
  | Reference runtime, no speed patches | 129.6 | 7.72 | | |
  | dsnative, no guesses | 123.6 | 8.09 | 41.7 | 74.6 ms |
  | dsnative, 3 guesses per layer | 111.9 | 8.94 | 30.8 | 64.0 ms |

  - **Results are unchanged:** the same 92.1% agreement and KL as before. Guesses and the hits-first order change no values here.
  - **13.4 of the 16 guessed reads per token were used,** a quarter fewer misses.
  - **The test is read-bound:** a cold cache and only 152 tokens, so most lookups miss, and reads run at about 10.5 GB/s, near the SSD's limit. It says little about warm, steady-state decoding, which needs a longer run (Next).
  - One buffer held the cache then, so it couldn't exceed 80.6 GiB (two slabs came later).
- **Faster than the reference runtime,** 2026-11-09. A cached replay went from 62.5 to **42.2 ms per token**, against the reference runtime's 49 ([run log](logs/run-fast-20261109.jsonl), [profile](logs/profile-fast-20261109.jsonl)):

  | Change | ms per token | Exact? |
  |---|---:|---|
  | Before | 62.5 | |
  | Each input fp8-quantized once (`attn_in`, `qr` and `ffn_in` were done 2–3 times); `wo_a` as one grouped dispatch; Engram's 48 row reads in parallel (4.4 → 0.8 ms) | 56.0 | Bit-identical logits |
  | Committing every 8 dispatches, so the GPU starts while the CPU encodes | 53.9 | Bit-identical logits |
  | `hc_mix` split over 16 threadgroups, with the Sinkhorn on one simdgroup (the same order of operations); `matvec` with coalesced loads, 8 rows per threadgroup; `router_topk` as a parallel argmax; `index_score` with a simdgroup per head; `attn_core` scoring keys with whole simdgroups and summing output over eight key groups | 42.2 | Summation order changes |

  - **Still at the noise floor:** 92.1% top-token agreement and KL mean 0.041 over steps 8–159, against 90.8–91.4% and 0.041–0.067 for the reference with one-ULP noise (see "The engine's drift is the reference's own noise" below). Routing ids, the shared expert and the MoE output stay bit-identical in all 40 layers; attention now differs by near-ties in 3 layers instead of 1.
  - **The router went from 7.1 to 1.1 ms, and `attn_core` from 121 to 80 µs per layer.** An intermediate `attn_core` with 256 threads ran at 237 µs: its output loop had too few threads. 1,024 threads in eight key groups fixed it.
  - Committing after every dispatch ran 41.0 ms, little better than every 8, at more CPU cost; `dsn_run --flush` sets it.
- **Profile,** 2026-11-09. `dsn_run --profile` replays 20 cached tokens a third time with each dispatch in its own command buffer, under phase labels the engine sets, and sums GPU time by phase and kernel ([log](logs/profile-decode160-20261109.jsonl)). 2,064 dispatches and 60 ms of GPU time per token:

  | Phase | ms per token | Dispatches | Main kernels |
  |---|---:|---:|---|
  | Routed experts | 12.9 | 240 | `gather_qmv` w1/w3 106 µs (355 GB/s), w2 88 µs (427 GB/s) |
  | Attention projections | 10.3 | 440 | `qmv_fast` 51 µs; `act_quant`, `rms_norm`, `rope_tail` |
  | Attention output | 9.0 | 520 | `wo_a` as 8 matvecs per layer, 21 µs each (~200 GB/s), and `wo_b` |
  | Router | 7.1 | 80 | `router_topk` 90 µs (one thread), gate matvec 88 µs (44 GB/s) |
  | hc mixes, pre, post, norms | 6.3 | 320 | `hc_mix` 68 µs (one threadgroup) |
  | Shared expert | 5.1 | 320 | `qmv_fast` 26 µs, `act_quant` 12 µs |
  | Attention core | 4.8 | 40 | `attn_core` 121 µs |
  | Indexer | 2.5 | 74 | `index_score` 201 µs |
  | Head, Engram, compressor, embedding | 2.4 | 30 | the head's matvec 1.2 ms (550 GB/s) |

  - **Run this way, the replay took 54 ms per token, against 62 normally.** The kernels overlap the CPU's encoding, where a normal batch waits for its layer's routing sync before the GPU starts.
  - The phases' GPU times sum to more than the wall time, because Metal overlaps independent command buffers.
  - Expert matvecs and the head already run near memory bandwidth. The cost is in the small kernels and their count.
- **The engine's drift is the reference's own noise,** 2026-11-09.
  - **Layer 3 is a rounding near-tie, not a bug.** [tests/debug_attention.py](tests/debug_attention.py) rebuilt layer 3's attention from the reference's code and compared its internals with ours ([log](logs/debug-attention-L03-20261109.txt)). q and the new kv row are identical. One value of the core's output differs: head 5, dim 437, whose f32 value, 0.0604247972, lies 3e-10 below the midpoint between two bf16 values. MLX's summation order rounds it down, ours rounds it up. fp8 fake-quant widens the step (0.0586 against 0.0625), and `wo_a` and `wo_b` spread it to 1,978 outputs. Matching it would take MLX's exact matmul order inside our attention kernel.
  - **On this test, the reference drifts as far from itself.** `smoke/dump_reference.py --perturb` moves every hc mix weight by one unit in the last place during decoding; three seeds were compared with the unperturbed dump by [tests/compare_runs.py](tests/compare_runs.py) ([log](logs/compare-noise-20261109.txt)):

    | Against the reference, steps 8–159 | Top-token agreement | KL mean | KL median | KL max |
    |---|---:|---:|---:|---:|
    | Reference, 1-ULP noise, seeds 1–3 | 90.8–91.4% | 0.041–0.067 | 0.0061–0.0074 | 0.16–0.31 |
    | dsnative | 90.8% | 0.080 | 0.0094 | 0.33 |

    Over 152 steps of accumulated state, one-ULP differences anywhere move about 9% of top tokens. dsnative sits at the edge of that range, as expected of a port whose sums run in a different order everywhere.
  - The noise dumps are at `~/dsnative-ref/noise{1,2,3}` on the Mac ([meta and per-step records](logs/)).
- **5. One token, all in memory,** 2026-11-09. [src/engine.c](src/engine.c) chains the tested kernels into a decode step: embedding, Engram, 40 layers, head, and every state update (window rings, compressed rows and indexer keys, compressor tails, Engram history). It syncs once per layer, to read the routing ids and load missing experts into an LRU slab, so 41 times per token. [src/dsn_run.c](src/dsn_run.c) decodes the dump's tokens from its saved state ([log](logs/run-decode160-20261109.jsonl)):
  - **It runs end to end.** The same top token as the reference at 138 of 152 steps.
  - **Layers 0–2 match within one element; layer 3 is where runs diverge,** as its attention check predicted, from a rounding near-tie (above). At later steps the divergence moves into layers 0 and 1, because each step reads window and compressed rows that earlier steps wrote: rare one-step differences accumulate in the state.
  - **Logits at the 9 dumped steps:** the same top token at 8; KL from 2e-8 to 0.33, averaging about 0.08.
  - **Speed:** 151 ms per token on the first pass with a 48 GiB cache, 76 ms of it reading experts. Replaying 20 tokens with every expert cached: **62 ms per token**, 56 ms of it waiting on the GPU, against the reference runtime's 49 ms. (The saved log is a later rerun, made with the server accidentally still loaded: 157 and 63 ms, the same results otherwise.)
- **4. One layer,** 2026-11-09. [metal/ops.metal](metal/ops.metal) holds every other op of a decode step, each mirroring the reference's MLX code. [src/dsn_layer_test.c](src/dsn_layer_test.c) checks them against the reference dump. Each stage takes the dump's inputs, so a difference points at that stage alone ([summary](logs/layer-summary-20261109.txt), raw `logs/layer-*-20261109.jsonl`):

  | Stage | Checked | Result |
  |---|---|---|
  | MoE: routing ids, shared expert, routed experts, sum | 40 layers × steps 8, 128, 159 | Same ids in 120 of 120; shared and full outputs bit-identical |
  | Attention: projections, RoPE, window, compressor, indexer, candidates, core, output | 40 layers, step 8 | Bit-identical in 39 layers; chosen positions identical in all 38 compressing layers |
  | Engram: hashing, row lookup, projection, gate | layers 1 and 14, step 8 | 3 of 40,960 elements differ, by one bf16 step |
  | Norm inputs to attention and the ffn | 120 | 8 of 1.2M elements differ, by one bf16 step |
  | `hc_post`, both | 120 | 78 of 4.9M elements differ, mostly by one bf16 step |
  | hc mix weights, routing weights (f32) | 120 | within 3.6e-7 |

  - Layer 3's attention output differs in 1,978 of 5,120 elements, by at most 0.0078: one bf16 step at magnitude 2, spread by the output projection. Likely a single rounding upstream. Not traced.
  - Attention and Engram are checked at step 8 only, since they need state, and the dump saves it only after the prefill. Milestone 5 covers the rest.
  - The indexer had only the path where every visible position fits in its top 512. The real top-k came later (above).
  - Engram's hash multipliers come from NumPy's seeded generator. [smoke/export_engram_hash.py](../smoke/export_engram_hash.py) saves them, with the primes and offsets, to `engram_hash.json` in the build folder.
  - Some MLX details that mattered: its softmax multiplies by `1/sum`; Metal has no `log1p`, so MLX defines its own; `np.save` can write MLX arrays in Fortran order.
- **3. Reference dumps,** 2026-11-09. [smoke/dump_reference.py](../smoke/dump_reference.py) runs the reference runtime without speed patches. It prefills the first 8 tokens of a fixed prompt, saves the sequence state, then decodes to 160 tokens one at a time, crossing the 128-slot window. At 9 steps it saves 18 points per layer, attention's compressed positions and the logits. That's 6,955 arrays, 165 MB, in `~/dsnative-ref/decode160` on the Mac ([meta and per-step record](logs/dump-decode160-20261109/)).
  - [tests/check_dump.py](tests/check_dump.py) checks that the dump holds together: each layer's input is the previous layer's output, the pre mix chains, the routing is well formed, and the logits match the per-step record. 1,071 checks, no problems ([result](logs/dump-decode160-20261109/check.txt)).
  - A second run gave the same hash over all arrays, so the reference is deterministic.
  - The runtime can't decode from an empty state: at position 0, the compressing layers' attention gathers from an empty buffer. Hence the prefill.
- **2. Kernels from MLX,** 2026-11-09. [metal/quantized.metal](metal/quantized.metal) holds MLX's `fp_qmv_fast`, `fp_qmv` and 8-bit affine `qmv_fast` arithmetic, with our own dense, gather and head entry points ([ARCHITECTURE.md](ARCHITECTURE.md#kernels)). `dsn_kernels` runs them on a layer's real weights with random inputs, and [tests/check_kernels.py](tests/check_kernels.py) recomputes each row with `mx.quantized_matmul`:
  - Layers 20 and 2: 25 of 25 cases bit-identical each. That covers every `mxfp8` projection, the three expert projections of six experts through the gather kernel, in bf16 and f32, and the head ([L20](logs/check-kernels-L20-20261109.txt), [L2](logs/check-kernels-L2-20261109.txt)).
  - The first run gave NaNs for the head: the mapped file left its tensors misaligned. The resident set now copies tensors to aligned buffers ([ARCHITECTURE.md](ARCHITECTURE.md#memory)).
  - The timings in those logs aren't speed figures: early cases ran before the GPU clocks rose, and the expert cases reread 113 MB that stays in the chip's cache.
- **1. Loaders,** 2026-11-09. `build.c` opens the build: settings, `layout.json`, 44 dense safetensors files, 43 expert files, 2 Engram files and the embeddings, checking every size, in 9 ms. `gpu.m` can wrap a mapped file in a Metal buffer without a copy, which the checksum uses; kernels need the aligned copies of `resident.c` instead (milestone 2). Checked with `dsn_inspect` and [tests/check_loaders.py](tests/check_loaders.py) ([inspect log](logs/inspect-20261109.jsonl), [result](logs/check-loaders-20261109.txt), [timing](logs/inspect-20261109.time.txt)):
  - All 1,352 dense tensors (8.23 GiB) match `mx.load` in dtype, shape and SHA-256, with none missing or extra.
  - All 801 expert parts sampled, 3 records per layer in both the `mxfp4` and affine layouts, match the offsets of the reference runtime's `format.py` and the bytes on disk.
  - A GPU checksum of every dense tensor, read through the mapped buffers, matches the CPU's.
  - The whole check took 13.2 s, with 8.9 GB peak resident, mostly the mapped dense files.
- **Toolchain:** `make` and `build/metal_smoke` on the Mac, 2026-11-09. `clang` from the Command Line Tools builds Objective-C against Metal. A shader compiled at runtime in 102.6 ms. The GPU reports a 112 GiB working set and an 80.6 GiB largest buffer. An empty commit-and-wait took 0.123 ms, close to the 0.13 ms per sync measured through MLX.
- **References pinned:** ds4 `b3f5018` and MLX v0.32.2 under `reference/src/`, hashed in [SHA256SUMS](../SHA256SUMS). Survey notes: [docs/ds4-survey.md](docs/ds4-survey.md), [docs/mlx-kernels.md](docs/mlx-kernels.md).

## Open questions

- Batches for DSpark verification: MLX switches to `qmv_wide` for 2 or more rows, with a different summation order. Port it when verify batches come (milestone 8), and compare against the same MLX path.

- Does the routing event keep the GPU busy across the id readback, as planned, or does it cost as much as a full sync? Measure in milestone 6.
- Can MLX's `gather_qmv` read experts from several slab buffers in one dispatch, or does each slab need its own dispatch? ds4 binds six per-expert buffers to one kernel, which is another option.
- How much do ds4's fused DeepSeek kernels need changing for our dense `mxfp8` weights? ds4's dense weights are Q8.
