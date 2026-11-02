# Overnight runs, 2026-11-02

The queue in [overnight-2026-11-02.sh](../../overnight-2026-11-02.sh) ran four steps from 00:06 to 05:04. Its log is [overnight-2026-11-02.log](../../overnight-2026-11-02.log). Each Go run started the server cold, at temperature 1.0 with Terminus-2.

| Step | What changed | Result |
|---|---|---|
| sweep-speed7 | `DEEPINFER_SPEC_BATCH=1`, three repeats | About +5% on code, smaller on prose |
| [custom-deepseek-spec-r2](custom-deepseek-spec-r2/TABLE.md) | Nothing: a repeat of [spec-r1](custom-deepseek-spec-r1/REVIEW.md) | 4/5, 15.85 tok/s |
| [custom-deepseek-nodspark-r1](custom-deepseek-nodspark-r1/TABLE.md) | DSpark off, speed patches on | 3/5, 11.43 tok/s |
| [custom-deepseek-spec-hard-r1](custom-deepseek-spec-hard-r1/TABLE.md) | Two harder tasks: logkv-store, stencil-bugfix | 2/2, 13.71 tok/s |

No code review ran on these runs. Swap stayed at 36.56 MiB throughout, and no server log has a traceback.

## Decode speed

Server decode in tok/s, by prompt size. Only requests with a prompt over 200 tokens and at least 50 output tokens count. [buckets.py](buckets.py) computed this from the server logs in [server/logs](../../../server/logs/).

| Run | 0–10K | 10–20K | 20–40K | 40K+ | All |
|---|---:|---:|---:|---:|---:|
| Baseline (no patches, no DSpark) | 10.09 | 9.96 | 9.94 | 9.54 | 9.93 |
| Patches, no DSpark | 11.73 | 11.54 | 11.28 | 10.87 | 11.43 |
| Patches and DSpark, r1 | 17.40 | 14.26 | 15.29 | 13.24 | 15.19 |
| Patches and DSpark, r2 | 17.98 | 15.83 | 16.10 | 12.74 | 15.85 |
| Patches and DSpark, hard pair | 17.69 | 11.68 | 13.45 | 13.23 | 13.71 |

- **The patches alone give +15%** (9.93 to 11.43).
- **DSpark gives a further +39%** (11.43 to 15.85). Its gain is largest on short prompts (1.53x) and smallest above 40K (1.17x).
- **The two DSpark repeats agree** within 4% overall.
- **Prompts above 40K are the slow spot:** 12.7–13.2 tok/s.
- **The hard pair ran slower** at 10–20K: 11.68 tok/s. The log doesn't record draft acceptance or the task, so the cause is unknown.

## Agent time and solve rate

The baseline is [custom-deepseek-fp4-r1](custom-deepseek-fp4-r1/), with no speed changes.

| Task | Baseline | spec-r1 | spec-r2 | nodspark-r1 |
|---|---|---|---|---|
| rowql | **22/23**, 75 min | 23/23, 51 min | **19/23**, 42 min | **22/23**, 52 min |
| dagrun | 20/20, 50 | 20/20, 30 | 20/20, 20 | 20/20, 40 |
| tagrle-codec | 9/9, 12 | 9/9, 12 | 9/9, 8 | **7/9**, 21 |
| logtally-cli | 9/9, 30 | 9/9, 7 | 9/9, 6 | 9/9, 14 |
| agenda-bugfix | 17/17, 9 | 17/17, 5 | 17/17, 5 | 17/17, 6 |
| Solved | 4/5 | 5/5 | 4/5 | 3/5 |
| Total agent minutes | 176 | 105 | 81 | 133 |

Responses that hit the 4096-token default were thrown away: 74.6 decode minutes in the baseline, 19.5 in r1, 2.8 in r2, 22.3 in nodspark-r1 and 10.9 in the hard pair. Some of the time gap between runs comes from this, not from speed.

**The failures look like chance, not DSpark.** r1 and r2 used identical settings and still split on rowql. rowql also failed one test in the baseline. Each task ran once at temperature 1.0. The failures:
- **spec-r2 rowql:** four tests on mixed-type columns and on an unknown column in an empty table (`TestNumberFormatting`, `TestSort`, `TestGroupAggregates`, `TestUnknownTableAndColumns`).
- **nodspark-r1 rowql:** `TestDrop` got an empty result after dropping columns.
- **nodspark-r1 tagrle-codec:** the decoder rejects runs its own encoder writes (`TestRoundTripRandom`), and rejects a long non-canonical run (`TestDecodeNonCanonical`).

The test output is in each task's `verifier/` folder.

## The hard pair against other models

| Task | DeepSeek, patches and DSpark | Qwen | Laguna |
|---|---|---|---|
| logkv-store | 36/36, 17 min, 9,806 tokens | 36/36, 27 min, 59,096 tokens | 34/36, 69 min |
| stencil-bugfix | 30/30, 41 min, 20,839 tokens | 30/30, 12 min, 36,611 tokens | 30/30, timed out at 120 min |

DeepSeek solved both, and wrote far fewer tokens than Qwen. The Qwen and Laguna runs are on the VM under `~/eval/runs/tb/custom-qwen-r1` and `custom-laguna-r1`.

## SPEC_BATCH repeat

Steady tok/s, 8K prompt, 400 tokens, DSpark on ([sweep-speed7.log](../../../smoke/logs/sweep-speed7.log)). The same hash means the same output.

| Workload | Run | Guesses off | Guesses on |
|---|---|---|---|
| Code | a, b, c (same output in all six) | 13.58, 13.65, 13.64 | 14.33, 14.33, 14.29 |
| Prose | a (same output) | 13.12 | 13.69 |
| Prose | b, c (off had other output) | 13.90, 13.92 | 13.77, 13.87 |

On code the gain is +5.2% with identical output, and SSD wait falls from about 43 to 38 ms per token. On prose the clean pair gives +4%, and the other runs differ in output, so they don't compare.
