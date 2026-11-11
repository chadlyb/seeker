# Serving: dsnative behind dsserve

How dsnative serves requests: TODO milestone 9. Terms are in [GLOSSARY.md](../../GLOSSARY.md).

## The shape

[dsserve](../../server/README.md) already does everything around the model: the OpenAI API, DeepSeek's chat encoding, tools in DSML, JSON grammars, sampling, keep-alives and the sandbox. Its worker thread uses only a small part of the reference engine's `LLM`: `stream(ids, params)`, `tokenizer`, `reset()`, `last_stats` and `dspark`. So dsnative takes that place, and everything else stays:

- **[src/dsnative.h](../src/dsnative.h):** a C API with plain arguments, built as `build/libdsnative.dylib`: open, close, reset, prefill (returning the last token's logits), step (returning logits), snapshot, restore, counters. It opens the engine with the settings measured best: provisional routing two layers ahead, no old next-layer guesses, the GPU filler, attention on the matrix units, and prefill through the matmul kernels (`prefill_fast`, equal to exact to rounding: KL 0.021, same reply NLL) with the next layer's experts read ahead.
- **[server/native_llm.py](../../server/native_llm.py):** `NativeLLM`, the same interface as `LLM`, through `ctypes`. Sampling, grammars and the output records come from the reference engine's own code (`sample_lp`, `Grammar`, `RequestOutput`), so a request samples the same way under either engine. Prefix reuse copies the reference's `_prefill`: the live sequence when the new prompt extends it, else a snapshot taken one token before the previous prompt's end (a follow-up turn in thinking mode diverges right after it).
- **dsserve:** `--engine native --native ~/dsnative` loads `NativeLLM` in place of `LLM`. The reference engine isn't loaded then: both caches together don't fit in memory.

Starting from an empty sequence needed one engine addition, `dsn_engine_reset`. Prefilling a dump's prompt from empty agrees with the reference as well as starting from the reference's saved state does ([log](../logs/prefill-phaseA-20261110.txt)).

## What's missing

- **DSpark.** `NativeLLM.dspark` is `None`, so decoding is plain. dsnative's DSpark gained 3–5% on agent text (TODO milestone 7), so this is a small loss.
- **Prefill speed.** About 40 tok/s from a cold cache (docs/prefill.md); a 1,700-token tool result waits about 40 s, against about 14 s in the reference. Decoding is faster than the reference's (18.6 tok/s on session replies), so a turn's total depends on the mix.
- **Images:** text only, as dsserve's reference mode.
- **Cancelling a prefill:** as in the reference, a request stops at its first token.

## Checks

- `server/test_native.py`: two chat turns through `NativeLLM` with greedy decoding; the second extends the first, so it shows prefix reuse in `last_stats`.
- `native/tests`: decoding and prefill exactness, as before. `dsn_run --from-scratch` prefills a dump's prompt from an empty sequence.
