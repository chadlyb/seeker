# ArgoDrive's read changes, and what transfers here

ArgoDrive reports 10.18 → 18.66 tok/s decode for DeepSeek V4.1 Flash Q4 on one drive of an M5 Max, and 22.25 on three drives ([PERFORMANCE.md](../PERFORMANCE.md#other-peoples-numbers)). This note asks which of its changes could speed up our runtime. It was read on 2026-11-08 from the project's docs; no code was run.

## Sources

- The project page: https://github.com/argonautlabsai/argodrive
- The engine, a fork of ds4, branch `argonaut-v41-benchmark`: https://github.com/argonautlabsai/ds4-argodrive
- Its write-ups on that branch: `argodrive/reproduce/V41-STACK.md`, `argodrive/reproduce/V41-ROUTER.md`, `argodrive/candidates/2026-09-27-ladder/README.md`, `argodrive/champions/2026-09-19/README.md`

## What the single-drive gain is made of

The "ladder" test compares upstream ds4 with the fork on the same laptop, drive and model file (`2026-09-27-ladder`):

| Rung | Steady decode, tok/s |
|---|---:|
| Upstream ds4 `bd66c40`, internal SSD | 10.18 |
| Fork, internal SSD only | 18.66 |
| Fork, internal + one enclosure | 21.05 |
| Fork, internal + two enclosures | 22.25 |

The ladder doesn't split the single-drive gain by change. The fork's stack adds these:

- **A larger expert cache:** 4,600 experts, against upstream's automatic 3,688. Sizes of 4,750 and 4,900 tripped the fork's swap guard (`V41-STACK.md`).
- **Many compute fusions** in ds4's Metal kernels: a fused router for the single-token top-6 case, BF16 rounding folded into producing kernels, and caches for pipeline-state and `getenv` lookups (`V41-ROUTER.md`, `V41-STACK.md`).
- **A flag readback:** a small kernel writes the chosen expert ids to a shared mailbox, and the CPU polls it and starts miss reads, without waiting for the command buffer to complete. Shared-expert work is encoded before the commit (`V41-STACK.md`).
- **Hits computed while misses load** (`champions/2026-09-19`).
- **A post-MoE flush and an eviction pre-scan:** +1.5% together (`V41-STACK.md`, 28 September).
- **Keep-alives:** a GPU kernel on 8 threadgroups and one busy CPU thread, on by default. The docs say they cost power, and give no separate measurement (`champions/2026-09-19`).
- **Read threads:** nine persistent ones. Eighteen were tried and rejected.

The co-occurrence prior and the hotlists help prefill only. Their docs show no decode gain from them.

## Against our runtime

| ArgoDrive change | Here |
|---|---|
| Read only routed experts, into a big cache | Already: `preadv` with `F_NOCACHE` into a 90 GiB cache, 4,893 slots ([PERFORMANCE.md](../PERFORMANCE.md#results)) |
| Start miss reads as soon as ids are known | Already, in effect: the per-layer `np.array(idx)` waits only for routing's inputs, and the shared expert is evaluated later |
| Compute hits while misses load | Already: hits first, then `async_eval` |
| Compute fusions | Partly: the Sinkhorn kernel and the sync patches. ds4's engine is a native one, which is the runtime port in [TODO.md](../TODO.md) |
| Eviction pre-scan, post-MoE flush | Not done; worth about 1.5% there |
| CPU and GPU keep-alive | CPU tested: 15–20% slower. GPU not tried |
| Replicas on extra drives, reads split by drive rate | Not possible without hardware |

So most of the 1.83x is either here already, or compute that a native engine does better. Upstream ds4's 10.18 matches our own starting point of 9.9, and we now reach 15–16 tok/s on the DSpark test without a native engine.

## What could transfer

1. **A second drive, with reads split across copies.** This is the one large read lever. ArgoDrive gained 13% from one Thunderbolt enclosure and 19% from two, on top of 18.66. Here reads take 30–40 ms per token, and a miss costs about its transfer time, 1.35 ms per 18.8 MB record. A drive adding about 6 GB/s to the internal 14 would cut that by about 30%. The runtime already splits one record across threads (`DEEPINFER_IO_SPLIT`, `store.py`), so splitting across files on two drives is a small change. It needs a Thunderbolt 5 NVMe enclosure and a drive of at least 400 GB for a full copy. ArgoDrive also uses partial, usage-weighted copies.
2. **Not a CPU keep-alive: it costs 15–20%.** One busy shell loop in a separate process, running beside `dspark_speed.py`, slowed decode on the same text from 16.2–16.3 to 12.7–13.0 tok/s on prose, and from 15.0–15.1 to 12.6–13.1 on code ([sweep-keepalive.sh](../smoke/sweep-keepalive.sh), [log](../smoke/logs/sweep-keepalive.log)). SSD wait didn't change, so the loss is in compute. The likely cause is a power or clock budget the CPU and GPU share, but that isn't measured. ArgoDrive's engine is native, so its busy thread may sit in a different place in the pipeline.
3. **A GPU keep-alive.** Not tried. Given the CPU result, it would likely cost more than it gains.

The CPU result has a practical use: other work on the Mac during inference, even one busy core, can cost this much.

## Memory on another machine, over Ethernet

Another machine's RAM doesn't help here, because a miss costs transfer time, not latency. An 18.8 MB record takes:

| Source | Rate | Time per record |
|---|---:|---:|
| Internal SSD | about 14 GB/s | about 1.35 ms |
| 10GbE | about 1.2 GB/s | about 16 ms |
| 2.5GbE | about 0.3 GB/s | about 60 ms |

The SSD's own access latency, under 0.1 ms, is a small part of 1.35 ms. A network copy could only add bandwidth beside the SSD, as one more replica, and 10GbE would add under a tenth.
