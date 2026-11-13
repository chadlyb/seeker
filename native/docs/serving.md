# Serving: dsnative behind dsserve

How dsnative serves requests: TODO milestone 9. Terms are in [GLOSSARY.md](../../GLOSSARY.md).

## The shape

[dsserve](../../server/README.md) already does everything around the model: the OpenAI API, DeepSeek's chat encoding, tools in DSML, JSON grammars, sampling, keep-alives and the sandbox. Its worker thread uses only a small part of the reference engine's `LLM`: `stream(ids, params)`, `tokenizer`, `reset()`, `last_stats` and `dspark`. So dsnative takes that place, and everything else stays:

- **[src/dsnative.h](../src/dsnative.h):** a C API with plain arguments, built as `build/libdsnative.dylib`: open, close, reset, prefill (returning the last token's logits), step (returning logits), snapshot, restore, counters, and `dsn_set_lossy` for the two optional lossy settings below. It opens the engine with the settings measured best: provisional routing two layers ahead, no old next-layer guesses, the GPU filler, attention on the matrix units, and prefill through the matmul kernels (`prefill_fast`, equal to exact to rounding: KL 0.021, same reply NLL) with the next layer's experts read ahead.
- **[server/native_llm.py](../../server/native_llm.py):** `NativeLLM`, the same interface as `LLM`, through `ctypes`. Sampling, grammars and the output records come from the reference engine's own code (`sample_lp`, `Grammar`, `RequestOutput`), so a request samples the same way under either engine. Prefix reuse copies the reference's `_prefill`: the live sequence when the new prompt extends it, else a snapshot taken one token before the previous prompt's end (a follow-up turn in thinking mode diverges right after it).
- **dsserve:** `--engine native --native ~/dsnative` loads `NativeLLM` in place of `LLM`. The reference engine isn't loaded then: both caches together don't fit in memory.

Starting from an empty sequence needed one engine addition, `dsn_engine_reset`. Prefilling a dump's prompt from empty agrees with the reference as well as starting from the reference's saved state does ([log](../logs/prefill-phaseA-20261110.txt)).

## The host program

Python runs from [server/pyhost.c](../../server/pyhost.c), a main program that `run-server.sh` builds on the Mac and starts in place of the venv's python. macOS decides some of Metal's behavior by the SDK the process's main program was linked against. The venv's python is a standalone build linked against SDK 15.5, and under it the same engine code prefilled at 83 tok/s where a program built on the Mac reached 133 ([log](../logs/serving-host-20261111.txt)). The interpreter and its packages are the same; only the main program differs.

**launchd's priority.** m5ctl's LaunchDaemon needs `ProcessType` `Interactive` in its plist (set on 2026-11-11). Without it launchd runs m5ctl and the servers it starts at priority 20, where a shell's processes run at 31, and the engine's threads couldn't raise themselves. With it they run at 31–37, and one 9,908-token prompt over HTTP prefills at 140 tok/s against 123, with 14 s of read wait against 24 ([log](../logs/serving-host-20261111.txt)).

## What's missing

- **Context: 131,072 tokens,** prompt and reply together (`dsn_context_limit`: `COMP_CAP` compressed rows per source layer, and the model has ratio-1 layers), the same as dsserve's prompt limit. dsserve refuses longer prompts with a 400 and stops replies there with `finish_reason: "length"`. The model itself is built for about 1M (65,536 positions × YaRN factor 16). Decoding slows with context, since the indexer scores every earlier compressed position: on the matrix units about +0.5 ms per token at 20K (0.13 ms for the scores, 0.32 for `index_select`), where the first kernel cost +2.4 ms ([log](../logs/index-mma-20261111.txt)).

- **DSpark.** `NativeLLM.dspark` is `None`, so decoding is plain. dsnative's DSpark gained 3–5% on agent text (TODO milestone 7), so this is a small loss.
- **Prefill speed.** About 89 tok/s over the realistic session's prompt turns ([docs/prefill.md](prefill.md)); a 1,700-token tool result waits about 15 s, and a 1,794-token first prompt from a cold cache about 22 s. Over the whole session dsnative takes 392 s against the reference's 673 s. A longer prompt runs each layer over up to 8,192 tokens at a time, so each expert is read once: 6,144 tokens from a cold cache take 52 s (the 9,600-token request below predates all this).
- **Images:** text only, as dsserve's reference mode.
- **Cancelling a prefill:** as in the reference, a request stops at its first token.

## Checks

- `server/test_native.py`: two chat turns through `NativeLLM` with greedy decoding; the second extends the first, so it shows prefix reuse in `last_stats`.
- `native/tests`: decoding and prefill exactness, as before. `dsn_run --from-scratch` prefills a dump's prompt from an empty sequence.
- `server/agent_check.ps1` (run on the PC, through the SSH tunnel to port 8041): an agent-shaped session over HTTP. The model gets two read-only tools over five repo files and answers a question about the code. On 2026-11-11 under m5ctl's `deepseek-flash-native` ([log](../logs/agent-http-20261111.jsonl)): five requests, tool calls in every round but the last, and a correct answer with file:line citations. The third request prefilled about 9,600 new tokens in 243 s, from a cold cache; the others reused 88–94% of their prompt.

## Running it

m5ctl has three entries on port 8041, of which one runs at a time. Clients and m5relay see the same server whichever is loaded.

| Entry | What it runs |
|---|---|
| `deepseek-flash-mac` | The reference engine |
| `deepseek-flash-native` | `run-server.sh --engine native --native ~/dsnative --cache-gb 95 --max-prompt-tokens 131072`: exact decoding |
| `deepseek-flash-native-fast` | The same with `--native-nowait-mass 0.85`: faster and slightly lossy |

Each native entry's `match` pattern ends at the end of its own command line, so m5ctl tells the two servers apart. Insert new options before the last one, so the patterns still match.

`--native-mirror DIR` reads 30% of each expert record from a byte-identical copy of the experts on the TB5 drive (the mirror; [TODO.md](../TODO.md) item 7): about +9% on exact replies and +7% on no-wait replies in the session benchmark. If dsserve can't read `DIR/experts/L00.bin` (the drive unplugged, or access denied), it logs a `warning` event and reads everything from the internal drive.

**Not yet on in m5ctl:** a server m5ctl starts runs under its LaunchDaemon, and macOS privacy controls (TCC) deny it the external drive: opening an expert file there fails with "Operation not permitted", though listing the folder works and the same read over SSH succeeds (2026-11-12). Turning it on needs the owner to grant that access in System Settings (Privacy & Security), then `--native-mirror /Volumes/TB5/dsv41-mac` after `--cache-gb 95` in both native entries (a copy with it is `~/.config/m5ctl/catalog.json.mirror-20261112`). The engine checks only the files' sizes, so a stale copy would give wrong outputs without an error: after the build's experts change, copy them again and check with `cmp`.

`run-server.sh` refuses to start while another engine runs (a llama.cpp server, a dsnative tool, another dsserve) or llmster holds a model: two engines at once wired all memory and panicked the Mac. m5ctl checks its budget before it starts the script; the refusal covers a start by hand. `DSSERVE_ALLOW_OTHERS=1` skips it.

Two optional, lossy settings for the native engine, off by default ([log](../logs/lossy-serving-20261111.txt)): `--native-nowait-mass 0.85` lets decoding go on without the lightest routed experts that aren't read yet (+17% decoding speed at +0.07% NLL on a session slice; +0.4% over the whole session in an earlier measurement), and `--native-prefill-keep 140` turns on bounded replay (−17% prefill time at +2.1% NLL). Add either to the m5ctl entry's `run-server.sh` arguments.
