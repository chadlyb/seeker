# Results: DeepSeek V4.1 Flash on a 128 GB Mac

All runs use **the reference runtime** (DeepInfer-Mac at `a4df33c`, reduced and sandboxed as [AUDIT.md](AUDIT.md) describes) on **our build** (the [converter](converter/README.md)'s 338 GiB output). Our own runtime doesn't exist yet.

## Through the server

Run on 2026-10-31 with `m5probe`, unchanged, through an SSH tunnel to [dsserve](server/README.md) at a 64 GiB cache. Raw output: [m5probe-20261031.txt](server/logs/m5probe-20261031.txt).

| Check | Result |
|---|---|
| Tools | Pass: `get_weather({"city": "Lisbon"})` |
| JSON schema | Pass, with correct facts about Go |
| Vision | Not run: this server handles text only |

| Prompt tokens | First token | Prefill | Decode |
|---|---|---|---|
| 824 | 12.4 s | 66 tok/s | 9.9 tok/s |
| 7,115 | 32.7 s | 218 tok/s | 9.6 tok/s |
| 29,328 | 113.6 s | 258 tok/s | 9.8 tok/s |

**Agent session** (a 27K fixed context, then one new question per turn):

| Turn | Prompt tokens | First token | Decode |
|---|---|---|---|
| 1 | 27,307 | 101.6 s | 9.6 tok/s |
| 2 | 27,435 | 2.2 s | 10.2 tok/s |
| 3 | 27,519 | 1.5 s | 10.4 tok/s |
| 4 | 27,597 | 1.7 s | 9.8 tok/s |

**Two requests at once** (1K tokens each): both succeeded, one after the other, in 37 s. Each still decoded at 9.6 tok/s, but total throughput fell to 3.4 tok/s, since most of the time went to prefill.

Swap stayed at 1.44 MiB. These numbers match the direct tests below, so the server adds no visible cost.

**Compared with the current baseline:** the oMLX engine runs Qwen 27B 8-bit at about 900 tok/s read and 18 tok/s write ([PLAN.md](PLAN.md)). This setup is about a third of that on prefill and about half on decode, and it runs a far larger model. Answer quality on real work is still unmeasured.

## Long prompts

Run on 2026-10-31 with [long_prompt.py](smoke/long_prompt.py). Raw log: [long-20261031.log](smoke/logs/long-20261031.log). It also holds the failed first attempts at 8K and 32K with a 32 GiB cache: our test text contained a special token, which we then replaced.

Each row is one fresh process with an empty cache, one greedy 64-token reply, then one follow-up turn of up to 32 tokens.

| Cache | Prompt tokens | First token | Prefill | Decode | Follow-up first token | Follow-up decode | MLX peak |
|---|---|---|---|---|---|---|---|
| 32 GiB | 1,018 | 15.3 s | 67 tok/s | 7.8 tok/s | 2.4 s | 7.8 tok/s | 42.1 GiB |
| 32 GiB | 8,018 | 34.5 s | 232 tok/s | 8.1 tok/s | 2.4 s | 7.9 tok/s | 44.4 GiB |
| 32 GiB | 32,018 | 123.2 s | 260 tok/s | 8.0 tok/s | 2.5 s | 8.1 tok/s | 44.5 GiB |
| 64 GiB | 1,018 | 14.6 s | 70 tok/s | 9.3 tok/s | 1.7 s | 11.2 tok/s | 73.4 GiB |
| 64 GiB | 8,018 | 36.1 s | 222 tok/s | 9.3 tok/s | 1.7 s | 11.0 tok/s | 75.7 GiB |
| 64 GiB | 32,018 | 119.7 s | 268 tok/s | 9.1 tok/s | 1.9 s | 10.3 tok/s | 75.8 GiB |

Swap stayed at 1.44 MiB throughout.

### What this shows

- **Decode doesn't slow with context**, at least up to 32K tokens.
- **Prefix reuse works.** Follow-ups reused all but 16 tokens and started in about 2 seconds at every size.
- **A bigger cache helps decode, not prefill.** Going from 32 to 64 GiB raised decode by about 15–40% and left prefill about the same.
- **The first prompt is the cost.** A new 32K prompt takes about 2 minutes. So does an edit near the start of a long prompt, because reuse only covers a matching prefix.
- **Compared with the paper's Air:** it reports 145 s at 1K tokens, 309 s at 3.8K, and 0.21–0.72 tok/s decode. The prompts differ, so this comparison is only rough.

### What this doesn't show

- **Bounded replay shapes the prefill number.** The runtime sends all prompt tokens through layers 0–20, but only the last 140 through layers 21–39 (`engine.py:4`). Those later layers see the rest of the prompt only through the compressed KV. DeepInfer does the same by default. Whether answers hold up on long prompts is an open quality question.
- **Reliability of the numbers:** one run per row, 64 output tokens, one body of text (DeepSeek's own code and docs).
- **Correctness:** the summaries read as accurate for that text, but nothing compares them with DeepSeek's official code.
- **Larger prompts:** nothing above 32K tokens was tested.
- **Other cache sizes:** the plan's 95 GiB case didn't run.

## Short prompts

See [AUDIT.md](AUDIT.md#smoke-test-result): sensible answers at 7–9 tok/s on three prompts of under 30 tokens.
