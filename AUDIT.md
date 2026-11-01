# Audit of the DeepInfer-Mac runtime

**Question:** can we run the reference runtime against our converted build, as a quick smoke test?

**Answer:** yes, with a reduced copy of the code inside a macOS sandbox. Reading found nothing malicious in the code a text-only run uses. Reading can't prove that, so the sandbox enforces the important limits. A smoke test shows whether the build loads and produces sensible text. It doesn't replace the parity checks in [PLAN.md](PLAN.md) Phase 4.

Audited on 2026-10-30 by reading commit `a4df33c552591f4562e9d584f4faff641697b58a`. Nothing from it has run. The extracted source is identical to the tarball, and the tarball matches `SHA256SUMS`. Those hashes were recorded when we downloaded it, so they show the copy hasn't changed since, not that the download was authentic.

## What was read

| Depth | Files |
|---|---|
| Line by line | `__main__.py`, `engine.py`, `store.py`, `weights.py`, `format.py`, `quant.py`, `model/model.py`, `model/ops.py`, `model/engram.py`, `convert/hf.py`, `convert/remote.py` |
| Pattern search only | `server.py`, `doctor.py`, `model/vision.py` |
| Line by line, later | `dspark.py`: see [DSpark audit](#dspark-audit) |
| Not read | `tests/`, `scripts/`, `examples/`, `paper/` |

The pattern search covered the package's imports, network, process and file calls, dynamic code loading, and encoded data. It found no `eval`, `exec`, pickle or encoded payloads, and no import hooks, `setup.py`, `conftest.py` or bundled binaries. The search for invisible Unicode characters failed, so that check is incomplete. `mx.compile` appears often, but it compiles MLX graphs, not Python source.

## Network, process and native code

| What | Where | Reached in a text-only run? |
|---|---|---|
| ModelScope and Hugging Face downloads, proxy bypass, custom DNS | `convert/hf.py` | **No**, unless one of the two paths below imports it |
| Import of that code by `doctor` | `doctor.py:15` | **No**, if we don't run `doctor` |
| Import of that code for remote Engram rows | `model/engram.py:215`, `weights.py:56` | **No**, only if the build has a `progress.log` with Engram unfinished. Ours has no such file |
| Image URL fetch | `model/vision.py:98` | **No**, only for image requests |
| Image fetcher and server | `server.py:18,36`, through `deepseek-recipe` | **No**, only for `serve` |
| `sysctl`, `vm_stat` with fixed arguments | `weights.py:17,26` | **No**, if `--cache-gb` is set |
| Custom Metal kernel | `model/ops.py:182` | **Yes.** Inline source, a plain sum over two arrays |

Importing `convert/hf.py` has side effects: `hf.py:86` runs `route` and replaces the `urllib3` connection function. So that file must stay out of the copy.

**File writes:** a text-only run writes one file, `engram_token_map.npy`, in the build folder (`model/engram.py:109`). It reads that file back with `np.load`, with pickle off by default.

## Dependencies

| Package | Needed for a text-only run? | State |
|---|---|---|
| `mlx`, `numpy`, `tokenizers` | Yes | Already in `~/vllm-metal/venv` (0.32.2, 2.3.5, 0.23.3) |
| `deepseek-recipe` | No, only for `chat` and `serve` | **Not installed, and no need to install it.** From `deepseek-ai`, MIT, with Rust libraries and Python bindings. Its image fetcher makes outbound requests. We read its GitHub page, not the package itself |
| `xgrammar` | No, only for structured output | Installed (0.2.8). Not imported by the smoke tests. [dsserve](server/README.md) imports it for JSON requests, inside the same sandbox |
| `fastapi`, `uvicorn` | No, only for `serve` | Installed, never imported |

DeepSeek's own `encoding/encoding.py` imports only the standard library, so it can render chat prompts in place of `deepseek-recipe`.

## Compatibility with our build

Checked by reading the loader against our output. Not yet confirmed by a run.

- **Layout:** file names, record order, 160-byte Engram rows and the `layout.json` fields all match.
- **Engram group size:** read from `layout.json` (`weights.py:62`), so our group of 32 applies.
- **Dense keys:** match what `model/model.py` asks for, including `.scales` and `.biases`.
- **Manifest:** our `manifest.jsonl` replaces `progress.log`, and the missing file selects the local Engram table.
- **Buffers:** a 32 GiB cache needs arrays well under this GPU's 86.6 GB buffer limit.
- **Stale comment:** `format.py:12` says 144-byte rows. The code computes 160.

## Containment for the smoke test

Tested on the Mac with our own script, using `sandbox-exec` (built into macOS, nothing installed, no system settings changed). `sandbox-exec` is deprecated by Apple but still works on macOS 27.2.

| Attempt inside the sandbox | Result |
|---|---|
| MLX GPU work | Works |
| Reading the build | Works |
| Connecting out, DNS lookup, opening a listening port | All blocked |
| Writing to the home folder or the build folder | Blocked |

This blocks network and file writes for native code too, which Python-level guards can't do. It still allows reads anywhere the user can read, and the temp folders stay writable. With no network, data read can't leave the process that way.

The plan:

1. Copy only what a text-only run needs to a new `~/deepinfer-smoke/`: `engine.py`, `store.py`, `weights.py`, `format.py`, `__init__.py`, `model/`. Leave out `convert/`, `doctor.py`, `server.py` and `dspark.py`, so that code can't load even by accident. `model/vision.py` stays because `model/model.py` imports it lazily; image requests never reach it.
2. Write a small driver of our own that calls `LLM` directly, with `--cache-gb`-style explicit sizing. Don't use `__main__.py`.
3. Run it under the sandbox with Python bytecode writing off, allowing one extra write path: `engram_token_map.npy`.
4. Unload llmster's models first (`lms unload --all`).
5. Run a few short greedy prompts at a 32 GiB cache. Record tok/s, hit rate, memory and swap.

Removing the copy afterward is optional; it isn't installed anywhere.

## Smoke test result

Run on 2026-10-31 under the sandbox, with [smoke.py](smoke/smoke.py) and [run-smoke.sh](smoke/run-smoke.sh), a 32 GiB cache and greedy sampling. Raw log: [smoke-20261031.log](smoke/logs/smoke-20261031.log).

| Prompt | Prompt tokens | First token | Output tokens | Decode | Cumulative hit rate |
|---|---|---|---|---|---|
| Capital of France | 16 | 10.0 s (cold cache) | 8 | 8.3 tok/s | 0.63 |
| Reverse a string in Python | 19 | 3.0 s | 16 | 7.3 tok/s | 0.67 |
| Train arrival time | 29 | 3.2 s | 64 (cut off by the limit) | 9.2 tok/s | 0.76 |

- **Text:** all three answers were sensible: "Paris", a correct `s[::-1]` function, and correct steps as far as the token limit allowed.
- **Memory:** MLX held 40.5 GiB (a 32 GiB cache plus about 8.5 GiB of dense weights) and peaked at 40.7 GiB. Swap didn't grow.
- **Writes:** the build gained only `engram_token_map.npy`. The sandbox log showed no failures.

These runs are very short, so treat the speeds as first impressions. [RESULTS.md](RESULTS.md) covers long prompts. `expert_GB_read` counts bytes requested, including speculation, so it isn't an SSD measurement.

## What a smoke test can and can't show

- **Can show:** the build loads, memory stays near the paper's figure, the text is sensible, and rough speed on this Mac.
- **Can't show:** that outputs match DeepSeek's official code. Sensible text from this port doesn't prove correctness, and bad text wouldn't say whether the build or the port is at fault.

## Other risks

- **Young project:** one author and a few days of history. Expect bugs, as [PLAN.md](PLAN.md) already says.
- **Not for later use as is:** `serve` was only searched, not read, and neither `deepseek-recipe` nor that server would be sandboxed in normal use. Audit it before running it.

## DSpark audit

Read line by line on 2026-10-31, at the same commit. Hash of `dspark.py`: `cd9799ea25d4154c`, the first 16 digits of its SHA-256.

- **Safety:** it imports only `time`, `numpy`, `mlx` and the runtime's own modules. It makes no network, file or process calls, and has no dynamic code loading or non-ASCII text. It runs in the same sandbox, and it's now in the deployed copy.
- **Blacklist gap:** `accept()` uses `_probs`, which skips the engine's token blacklist. So a corrected or bonus token could rarely be a blacklisted special token.
- **Sampling order:** `_probs` applies top-k before top-p, and the engine does the reverse. Top-p 1.0 and top-k 0 make this moot in our runs.
- **Not exact on our build:** greedy output differs from plain decoding, because batched and single-token forwards differ. See [PERFORMANCE.md](PERFORMANCE.md#batches-dont-match-single-tokens).

`dsserve` doesn't enable DSpark, because it's slower here.
