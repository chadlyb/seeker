# Glossary

Converter-only terms (stage, task, manifest, stride and others) are in [converter/GLOSSARY.md](converter/GLOSSARY.md).

## Model

- **Routed expert:** one of the 384 feed-forward blocks per layer. The router picks 6 per token.
- **Shared expert:** the feed-forward block every token uses. Kept resident.
- **Dense part / resident set:** everything except routed experts and Engram rows: attention, routers, shared experts, norms, head. About 8 GiB in our build.
- **Engram:** a 196B-parameter lookup table, addressed by n-gram hashes of the tokens. Each token reads a few small rows, not a matrix.
- **Oracle:** DeepSeek's official PyTorch reference (`inference/model.py`), used to check a port's outputs.

## Runtime

- **Reference runtime:** DeepInfer-Mac's Python and MLX runtime, reduced and with our speed patches. dsserve runs it, and dsnative checks its values against it.
- **dsnative:** our own engine in C, Objective-C and Metal, in [native/](native/README.md).
- **Expert record:** one routed expert's quantized weights, stored contiguously and page-aligned, so a single read loads it.
- **Expert cache / slab:** preallocated GPU-visible memory holding recently used expert records, evicted least recently used first.
- **Hit rate:** the share of a token's routed experts already in the cache.
- **Speculation / lookahead / expert guess:** reading likely next-layer experts while the current layer computes. Not the same as speculative decoding.
- **Speculative decoding / DSpark:** drafting a few tokens with three small layers, then checking them with the full model in one batch. Enabled with `DEEPINFER_ENABLE_MTP_VARLEN=1`.
- **Partial accept / re-feed:** a DSpark round where the full model accepts only some drafts. The runtime then restores a snapshot and feeds the accepted tokens again (the re-feed); `DEEPINFER_NO_REFEED` trims the state instead.
- **Small-batch path:** our decode-style handling of forwards of up to 8 tokens (`DEEPINFER_SMALL_BATCH`). It makes speculative decoding pay off here.
- **Speed patch:** a runtime change in [smoke/speed_patches.py](smoke/speed_patches.py), turned on by an environment variable. `run-server.sh` turns the tested ones on by default.
- **Horizon:** how many layers ahead an expert guess looks (`DEEPINFER_SPEC_HORIZON`). The runtime's default is 1.
- **Truncated response:** a reply that hit the server's 4096-token default for `max_tokens`. Terminus-2 throws it away and asks again, so its decode time is lost.
- **Steady tok/s:** decode speed in a benchmark after its warmup tokens, as [dspark_speed.py](smoke/dspark_speed.py) reports it.
- **Prefill:** running the prompt through the model before the first output token.
- **Decode:** generating output tokens, one at a time.
- **Bounded replay:** a prefill shortcut. Layers 0–20 process the whole prompt, and layers 21–39 process only the last 140 tokens. It changes the output measurably (dsnative: KL 0.023 after a 1,024-token prompt).
- **Layer-major prefill:** dsnative's prefill, which runs each layer over every prompt token before the next layer, so each expert is read once for all its tokens.
- **Attention split:** in dsnative's fast prefill (`prefill_fast`), attention's projections run as matmuls over all of a layer's rows, and only its core goes block by block.
- **Prefill read-ahead:** in dsnative's prefill (`prefill_ahead`), the next layer's router runs on the current layer's rows, and the experts it picks are read as guesses while the current layer computes.
- **Span and chunk (prefill):** dsnative prefills a prompt in spans of up to 8,192 tokens. Within a span, each layer runs over all the rows before the next layer, 2,048 rows (a chunk) at a time, so each expert is read once for the span.
- **Cold record:** an expert record at the cold end of the cache, the first to be replaced. Guesses go in cold, and so do the records a prefill layer read, so they replace each other and not what decoding used.
- **No-wait mode:** dsnative's optional, lossy decoding. A routed expert that isn't in the cache yet is left out, the lightest first, while the experts kept carry a set share of the routing weight (85% in the served entry).
- **Matrix units:** the M5 GPU's matrix-multiply hardware, reached through Metal 4's MetalPerformancePrimitives. dsnative runs prefill's matmuls, attention's core and the indexer's score on them.
- **Host program (pyhost):** the small main program, built on the Mac, that starts dsserve's Python. Metal ran slower in a process whose main program was linked against an old macOS SDK.
- **Prefix reuse:** skipping prefill for the part of a new prompt that matches what the model already processed.
- **Miss / read:** a miss is a routed expert the cache lacks when the layer needs it. Reads count every record loaded from the SSD, guesses included. The reference runtime and dsnative count misses differently, so their comparisons use reads.
- **Demand read:** a read of an expert its layer has routed to and is waiting for, as opposed to a guess. dsnative's read queue serves demand reads first, and a guess its layer routes to becomes one.
- **Mirror:** a byte-identical copy of the build's `experts/` on a second drive (on the Mac, `/Volumes/TB5/dsv41-mac`). With one, dsnative reads each record's first 70% from the internal drive and the rest from the mirror at once.
- **Provisional routing / the probe:** at a layer waiting for expert reads, dsnative runs the next layers ahead on the output so far and reads the experts their routers pick. It only starts reads early, so outputs don't change. See [native/TODO.md](native/TODO.md) item 1.
- **Dry pass / dry layer:** one layer run by the probe, which leaves the sequence state as it found it. A full dry layer runs attention, the hc mixes and the router; a **lite** one skips attention and the shared expert, which costs about a seventh as much but guesses worse.
- **Reference dump:** the reference runtime's saved sequence state, tokens and activations, written by [dump_reference.py](smoke/dump_reference.py). dsnative starts from the state and checks against the rest.
- **Noise floor:** how far the reference drifts from itself when its hc mix weights move by one unit in the last place. dsnative's accuracy goal is to stay within it.
- **Filler:** tiny busy work dsnative runs on the GPU while it waits for reads, because an idle GPU drops to a slower clock and stays there for a while.
- **Session benchmark:** a real agent session's tokens decoded by dsnative from a reference dump of the first turn, timed on reply tokens ([native/TODO.md](native/TODO.md)).

## Project

- **Reference runtime:** DeepInfer-Mac's engine, pinned at `a4df33c`. We run a reduced copy of it in a sandbox.
- **Build:** the converter's output, at `~/models/dsv41-mac` on the Mac. The current one keeps the original FP4 experts, at 398 GiB. The earlier one used the paper's 2/3/4-bit scheme, at 338 GiB.
- **dsserve:** our OpenAI-compatible server, in [server/](server/README.md).
- **1017:** the `DeepSeek-V4.1-Flash-1017` release, the one we use. It has different weights from the original `DeepSeek-V4.1-Flash`.
