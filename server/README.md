# dsserve: a local server for DeepSeek V4.1 Flash

`dsserve` serves `/v1/chat/completions` on `127.0.0.1` of the Mac. It uses the Python standard library, plus the audited reference runtime and DeepSeek's own `encoding.py`. It runs inside the macOS sandbox from [../AUDIT.md](../AUDIT.md), with one local port open.

Measured results are in [../RESULTS.md](../RESULTS.md).

## Start and stop

[deploy.sh](../deploy.sh) copies the code to the Mac's `~/deepinfer-smoke/`, beside the reduced runtime. On the Mac:

```bash
~/deepinfer-smoke/run-server.sh --cache-gb 90
```

The 90 GiB cache suits the current build, and peaked at about 102 GiB of MLX memory in tests. It held for a 4-hour benchmark run with no swap growth ([results](../RESULTS.md)). To stop it:

```bash
pkill -f dsserve.py
```

### With dsnative

`--engine native` serves through our own engine ([native/docs/serving.md](../native/docs/serving.md)) instead of the reference runtime. Build dsnative on the Mac first (`cd ~/dsnative && make`), then:

```bash
~/deepinfer-smoke/run-server.sh --engine native --native ~/dsnative --cache-gb 95
```

Sampling, grammars and the API are the same. Over a recorded agent session, prompts prefill at about 96 tok/s and replies decode at 19.5 tok/s, both faster than the reference; decoding is plain, without DSpark. Two optional, lossy settings trade a little accuracy for speed: `--native-nowait-mass 0.85` and `--native-prefill-keep 140` ([native/docs/serving.md](../native/docs/serving.md#running-it)). [test_native.py](test_native.py) checks the engine through the same interface without HTTP.

`run-server.sh` does two things before it starts the server, under either engine:
- **It refuses to start beside another engine:** a llama.cpp server, a dsnative tool, another dsserve, or a model held by llmster. Two engines at once wired all memory and panicked the Mac. `DSSERVE_ALLOW_OTHERS=1` skips the check.
- **It starts Python from `pyhost`,** which it builds from [pyhost.c](pyhost.c) when missing or out of date. The venv's python is linked against an old macOS SDK, and Metal work ran about 40% slower under it ([native/docs/serving.md](../native/docs/serving.md#the-host-program)).

`run-server.sh` turns on these speed changes by default:
- the one-kernel hc Sinkhorn (`DEEPINFER_HC_KERNEL`),
- DSpark speculative decoding (`DEEPINFER_ENABLE_MTP_VARLEN`),
- the speed patches (`DEEPINFER_ASYNC_EXPERTS`, `DEEPINFER_NO_INDEX_EVAL`, `DEEPINFER_SMALL_BATCH`),
- expert guesses during small batches (`DEEPINFER_SPEC_BATCH`),
- cheaper host sampling, with the same distribution (`DEEPINFER_FAST_SAMPLING`),
- a state repair in place of DSpark's re-feed after a partial accept (`DEEPINFER_NO_REFEED`).

The first three decoded about 1.5x faster in real agent sessions, and the guesses add about 5% in short tests ([results](../PERFORMANCE.md#speed-patches)). Fast sampling adds about 2.5% to DSpark decoding, and saves about 90 ms per round when a client sends `top_p` below 1 ([results](../PERFORMANCE.md#host-sampling)). The state repair adds 5–14% ([results](../PERFORMANCE.md#partial-accepts-without-a-re-feed)). To turn one off, set its variable to empty, for example `DEEPINFER_ENABLE_MTP_VARLEN= ./run-server.sh ...`. The `loaded` line in the log shows which are on.

To reach it from the PC, open a tunnel:

```bash
ssh -N -L 127.0.0.1:8041:127.0.0.1:8041 mac
```

The API is then at `http://localhost:8041/v1`, with the model name `deepseek-v4.1-flash-1017`. The name in a request is ignored.

## What it supports

- **Chat:** streaming and non-streaming, with `temperature`, `top_p`, `seed`, `stop` and `max_tokens` (32,768 when a request sets none; thinking counts toward it). Under dsnative, which holds 131,072 tokens of prompt and reply together, a longer prompt gets a 400, and a reply stops with `finish_reason: "length"` where the sequence fills.
- **Tools:** DeepSeek's DSML format, translated to and from OpenAI's. `tool_choice: "none"` turns tools off; other `tool_choice` values are ignored.
- **JSON:** `response_format` with `json_schema` or `json_object`, enforced by `xgrammar`.
- **Thinking:** send `"thinking": {"type": "enabled"}`, and optionally `reasoning_effort`. Off by default. It has passed unit tests only, not a real run.
- **Usage:** `usage.prompt_tokens_details.cached_tokens` reports reused prompt tokens.
- **Keep-alive:** a byte every 10 seconds during long prefills, so clients don't time out. Streams send an SSE comment, and other requests send JSON-safe spaces.

`GET /health` and `GET /v1/models` also work.

## Limits to know about

- **One conversation stays cached.** The runtime keeps one live prefix. A second conversation, such as a subagent, replaces it, and the first pays the full prefill when it returns. A 30K context costs about 2 minutes each time.
- **Prompt edits are costly.** Reuse covers only a matching prefix, so an edit near the start of a prompt re-reads everything after it.
- **Requests run one at a time.** Others wait in a queue.
- **A running prefill can't be cancelled.** If a client leaves, the server stops at the first token.
- **Text only.** Images get a 400. That also keeps the reference's URL-fetching code out of reach.
- **Special tokens in text:**
  - `<｜deepseek_image｜>` in a message gets a 400, from `encoding.py`. An agent reading DeepSeek's own source could hit this.
  - Other special tokens in text, such as `<｜User｜>`, are tokenized as real control tokens. Untrusted text could use them to fake conversation structure.
- **Malformed tool calls come back as plain text**, so a client sees the raw DSML rather than an error.
- **128K prompt limit by default** (`--max-prompt-tokens`). Nothing above 32K has been tested.
- **No authentication.** It relies on binding to `127.0.0.1`. Any process on the Mac can call it.

## Containment

| Check | Result |
|---|---|
| Listening address, from `lsof` | `127.0.0.1:8041` only |
| Connection from the LAN | Refused |
| Sandbox: outbound internet, NAS, llmster's port, DNS | Blocked |
| Sandbox: binding any other port | Blocked |
| Sandbox: writing outside the temp folders and the token map | Blocked |
| Host header other than `localhost` or `127.0.0.1` | 403 |
| Content type other than JSON | 415 |

The sandbox would allow binding port 8041 on all interfaces. So `HOST` in `dsserve.py` is what keeps it on loopback, not the sandbox.

The log holds counts and timings only, never prompts or replies.

## Tests

The tests use a fake model and need only DeepSeek's `encoding.py`:

```bash
python -I -B test_dsserve.py ~/models/dsv41-mac
```
