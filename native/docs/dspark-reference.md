# DSpark in the reference runtime

How the reference runtime does speculative decoding, as a guide for dsnative's port ([ARCHITECTURE.md](../ARCHITECTURE.md#speculative-decoding), [TODO.md](../TODO.md)). Read from the code; nothing here was run.

Paths: R is `reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a/deepinfer_mac/`, SP is `smoke/speed_patches.py`, MLXQ is `reference/src/mlx-1f8e74e3f12f31365464a6867c6579f0e9b29d85/mlx/backend/metal/quantized.cpp`, all from the repository root.

## Switches

- `DEEPINFER_ENABLE_MTP_VARLEN` turns DSpark on (R/engine.py:249).
- `DEEPINFER_USE_NEXTN_DECODE` sets the draft length, by default `dspark_block_size` = 5 (R/engine.py:250).
- `DEEPINFER_SMALL_BATCH=N` (ours, SP:83-134; the server uses 8) is the fast path for batches of 2 to N.
- `DEEPINFER_NO_REFEED` (ours, SP:238-344) trims the state after a partial accept instead of re-feeding.

## A round

### What the draft layers read

The draft layers' input isn't the last hidden state. It's the input to layers 37, 38 and 39, each averaged over its 4 hc streams and joined into [L, 3 × 5120] (R/model/model.py:954-955, 967; `dspark_target_layer_ids` at :67). Stage 0 maps it to 5120: `main_x = rms_norm(main_proj(hidden), main_norm)` (R/dspark.py:94-95).

`main_x` never joins the residual stream. Each of the three stages projects it with its own `wkv`, `kv_norm`, RoPE and fp8 fake-quant, and writes it as a key (= value) into that stage's own 128-slot window (`mtp_rings`) at the target position (R/dspark.py:37-38, 61-69). Prefill seeds the windows with every prompt position (R/dspark.py:97-107, 172). After each round, the accepted positions are seeded too (:209).

### The draft block

- The block is 5 tokens: the current token and 4 noise tokens, id 128799 (R/dspark.py:114; R/model/model.py:65-66). Their embeddings go into all 4 hc streams, with `pre_mix = [1, 0, 0, 0]` (R/dspark.py:115-117).
- All 5 positions go through the 3 stages in one pass; the stages run one after another (R/dspark.py:118-119).
- Attention sees the stage's window over positions (p − 128, p] plus the whole block, in both directions: no causal mask inside the block (R/dspark.py:43-45).
- Then `hc_pre`, the last stage's own `norm`, and the main model's head (R/dspark.py:120-121).

### Chaining the drafts

Tokens come out one row at a time through the Markov head (R/dspark.py:123-130):

```python
lg = logits[i] + self.markov_head @ markov_embed[prev]; prev = E.sample(lg_np, sp, rng)
```

Each draft has a confidence, `sigmoid(concat(h, markov_emb) @ conf.T)` (R/dspark.py:131-132). The round drafts the longest prefix whose running product of confidences stays at or above 0.5, capped by the draft length and the tokens left (R/dspark.py:75, 198-201). By default (`ADAPTIVE`), the runtime also switches between plain and speculative decoding by measured throughput, probing every 16 steps (R/dspark.py:73, 136-162).

### Verifying

The batch is the current token plus the k drafts, at most 6, run with all rows' logits and hidden states (R/dspark.py:202-205). A snapshot is taken only if k > 0, after the draft, so it already holds the draft's window seeding.

### Accepting (R/dspark.py:237-253)

- At temperature ≤ 0: argmax match, stopping at the first mismatch, which yields the full model's argmax instead:
  ```python
  if int(np.argmax(vlog[j])) != d: return j, int(np.argmax(vlog[j]))
  ```
- Otherwise, standard rejection sampling: reject when `rng.random() * q[d] > p[d]`, then draw the replacement from `max(p − q, 0)`, normalized. After a full accept, the bonus token comes from the last row.
- The default temperature is 1.0 (R/engine.py:40), so sampling is the default.

### After the verify

- **Full accept:** nothing to undo. The draft windows are seeded with the accepted rows' hidden states, and the next round starts from the last row (R/dspark.py:209, 220).
- **Partial accept, the reference way:** restore the snapshot, then re-feed the kept tokens to get fresh hidden states (R/dspark.py:206-208).
- **Partial accept, `DEEPINFER_NO_REFEED`:** `trim_state(M, st, snap, acc + 1)` (SP:343-344), using compressor rows kept by `keep_compress_rows` (SP:268-292):
  - window rings: slots past the kept positions get the snapshot's rows and positions back;
  - ratio-1 compressor: `groups = kept`; ratio-2: `have = len(old tail) + kept`, `groups = have // ratio`, and the tail is rebuilt from `rows[groups * ratio : have]`;
  - compressed rows and indexer keys are cut to `n + groups`;
  - `tokens`, `compressed_ids` (Engram's history) and `pos` are cut to the kept length.
  The draft windows aren't trimmed, since the verify doesn't touch them. The state is bit-identical to re-feeding when 2 or more tokens are kept (PERFORMANCE.md:357-370).

### The state that rolls back

`SeqState.snapshot/restore` (R/model/model.py:294-316): the 40 window rings and the 3 draft windows; each compressor's row counts, `tail_kv` and `tail_score`; `tokens`, `compressed_ids` and `pos`. The hc streams, the shared top-k and candidates, and the routing live only inside one forward.

## The draft layers

- **Files:** `dense/M{0,1,2}.safetensors`, with fp8 Linears as mxfp8 and the rest as shipped, bf16 or f32 (R/weights.py:71-76; R/convert/remote.py:79-97). Experts in `experts/M{0,1,2}.bin`, always affine: w1 and w3 2-bit, w2 3-bit, group 64, bf16 scales and biases (R/format.py:86-87). 128 experts, top 3 (R/model/model.py:69-70, 89-92). A record is 12,533,760 bytes (`layout.json`).
- **Extra weights:** stage 0 has `main_proj` (mxfp8, [5120, 15360]) and `main_norm`. The last stage has `norm`, `markov_head.embed`, `markov_head.head` (rank 256) and `confidence_head.proj` (R/dspark.py:80-86).
- **Forward** (`DSparkBlock(Block)`, R/dspark.py:32-58): the main layer's hc mixes, `hc_pre`/`hc_post`, `attn_norm`, `ffn_norm`, and the MoE (sqrt-softplus gate, bias pick, shared expert, route scale 1.5). No compressor, indexer, candidates or compressed attention (`is_backbone=False`, R/model/model.py:338-339), and no Engram. Attention is the window only, with its own q, kv and output projections and `attn_sink`. The head is the main model's, after the last stage's own norm, plus the Markov bias.

## The main model's forward for L > 1 (R/model/model.py:901-968, 478-535)

- **Window attention:** query row i at position pos sees positions pos − 127..pos. Those at or after the chunk's start index into the chunk itself; older ones come from the ring when its slot holds that position. So rows see earlier rows of the chunk, causally (R/model/model.py:488-494). The ring then takes the chunk's newest min(L, 128) rows (:528-534).
- **Compressor** (R/model/model.py:369-387, 497-511): ratio 1 gives one `rms_norm(c_wkv(x))` per row. Ratio 2 prepends the old tail, pools full pairs as Σ kv · softmax(score over the pair), norms them, and keeps a leftover as the new tail. New rows get RoPE at their group position and fp4 fake-quant, and are appended before attention.
- **Indexer** (R/model/model.py:391-445): the owning layers append the chunk's keys first. Each query row scores T = (start + L) // ratio keys, masked past its own `visible = (pos + 1) // ratio`. Layer 20 builds the candidate mask (top 2,048 blocks of 8, with the last block forced in, :550-567). Then each row takes its top 512 (:538-547).
- **Routing and experts:** per row (R/model/model.py:592-602), then over the union of expert ids. The small-batch path gathers (row, slot) pairs sorted by slot, with three `gather_qmm` calls per group, resident experts first, and scatter-adds the results (SP:83-134). Decode sums its experts as `y + o.sum(axis=0)` instead (:682), a different order.
- **hc and Engram:** per row (R/model/model.py:822-834; R/model/engram.py:112-137).

## MLX's kernel choices (MLXQ)

- Dense `quantized_matmul` (MLXQ:1752-1830): with a row limit from `get_qmv_batch_limit(K, N)`, M at or above it takes `qmm`; M ≥ 2 below it takes `qmv_wide` for the fp modes (always) and for affine on GPU generation 15 or later (MLXQ:537-540); one row takes `qmv`.
- The limits (MLXQ:85-143) are about 13 rows for this model's dimensions, so verify batches of 2–6 use `qmv_wide`, a different summation order from `qmv`.
- `gather_qmm` with the experts' [n, 1, 1, dim] input is always `gather_qmv`, one row per pair (MLXQ:1898-1945). `wo_a` uses `gather_qmm` with M = L (R/model/model.py:150-157).

## Measured (PERFORMANCE.md)

- **Old batch path** (:92-105): 87–93% of drafts accepted, 3.1–4.0 tokens per round, and slower than plain decoding.
- **Small-batch path** (:232-248): ms per token for batches of 1/2/4/6 is 95.5/77.6/61.4/55.5. DSpark on prose 13.3 tok/s against 10.9 plain; code 13.7 against 10.3; 90–94% accepted, 3.5–4.4 tokens per round.
- **Real agent sessions** (:254-261): 9.9 → about 15.3 tok/s; about 17 on short prompts, about 13 above 32K.
- **`NO_REFEED`** (:357-370): +14% on prose, +5% on code.
- **Cost:** a verify round costs about 60 ms plus about 45 ms per token checked (:386). Batch rows agree with single tokens on 91.7–96.7% of top tokens, and greedy DSpark first diverged from plain decoding at token 71 of 400 (:107-120; AUDIT.md:114).
