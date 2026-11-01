# Agent team test: Qwen writes, DeepSeek reviews, Qwen fixes

Question: does a review pass by the slow, large DeepSeek build improve code that the fast Qwen model on the PC already wrote?

Answer, from one run on three tasks: **yes on `rowql`, where it found both medium defects, and no on the other two.** It cost much more time than writing the code. The result needs a repeat, and DeepSeek reviewed without any way to run code.

## Method

1. **Write.** We rebuilt Qwen's code from `custom-qwen-r1` for `rowql`, `dagrun` and `tinyvm-interp` by replaying its commands. All hidden tests pass on the rebuild: 23/23, 20/20 and 20/20.
2. **Baseline.** A Claude subagent wrote and ran break tests, without seeing DeepSeek's review. It verified 11 defects: [baseline/NOTES.md](baseline/NOTES.md).
3. **Review.** DeepSeek's FP4 build got the spec and the code, and nothing else. It saw no tests and had no tools ([script](scripts/deepseek_review.py)). Temperature was 1.0, thinking off, 16K output.
4. **Final list.** `rowql` and `dagrun` hit the output cap with no conclusion, so a second request asked DeepSeek to finish from its own notes ([script](scripts/deepseek_triage.py)). `tinyvm-interp` finished unaided.
5. **Fix.** Qwen ran through Harbor with its code in `/app` and DeepSeek's list in the instruction. The instruction warned that the reviewer could be wrong, and told Qwen to test each claim and fix only real defects.
6. **Score.** I tested DeepSeek's new claims against Qwen's code and the reference, rebuilt the fixed code, and reran the hidden and baseline tests ([claims](lead/check-claims-output.txt), [rebuild](lead/rebuild-fixed-output.txt), [differential](lead/fixed-rowql-diff.txt)).

## Review quality

| Task | DeepSeek's claims | Real | False alarms | Baseline defects missed |
|---|---:|---:|---:|---|
| rowql | 5 | 3 | 2 | R3, R4, R6, R7, R8, all low |
| dagrun | 0 | 0 | 0 | D1, D2, both low |
| tinyvm-interp | 1 | 0 | 1 | T1, low |
| **Total** | **6** | **3** | **3** | **8 of 11, all low** |

**Real claims:** chained comparisons (R1, medium), non-regular `.csv` files (R2, medium) and the group-key collision (R5, low). So it found both medium defects, and 3 of the 11 baseline defects.

**False alarms:**
- `take 5.0`: the spec defines INT as a literal without a fractional part, and Qwen and the reference both reject it. DeepSeek hedged on this one in its notes.
- `take 99999999999999999999`: Qwen and the reference both reject it, so I don't count it as a defect. The spec doesn't settle it: "all rows if `n` is larger" could support DeepSeek's reading.
- `MinInt64 / -1` panics in `tinyvm-interp`: false. It returned `MinInt64`, and `mod` returned 0.

## What the fix pass did

| Task | Hidden tests after | Agent time | Output tokens | Result |
|---|---|---:|---:|---|
| rowql | 23/23 | 8 min | 28,352 | Fixed R1, R2 and R5. Kept `take 5.0` as an error. Clamped huge `take` and `skip`. |
| tinyvm-interp | 20/20 | 3 min | 8,065 | Tested the claim, called it false and changed nothing. |

- **Qwen filtered well.** It rejected the false `MinInt64` claim by running a test, and it kept the correct `take 5.0` behavior. It accepted one debatable claim, so huge `take` values now differ from the reference.
- **No regressions found.** In the baseline's differential tests, the chained-query mismatch groups fell from 4 to 1. The mismatches I sampled all come from the duplicate-column ambiguity, which the baseline doesn't count. On the fixed code, the group-key collision no longer occurs, and a FIFO and a dangling symlink no longer stop the CLI.
- **Eight low defects remain,** since DeepSeek didn't report them.

## Cost

| Step | Time |
|---|---:|
| Qwen writes three tasks | 55 min |
| DeepSeek reviews, including final lists | 71 min |
| Qwen fixes two tasks | 11 min |
| Team total | **137 min** |

Output was 39,892 tokens from DeepSeek at about 9 tok/s. Almost all of it was reasoning in the reply rather than the final report.

## How the review format failed

With thinking off, DeepSeek reasoned in the reply and retracted many claims as it went. `dagrun` used all 16,384 tokens and 28 minutes, then reported that it had reached no conclusion. That's honest, but it bought nothing. A better design would ask for short, bounded output, or give the model tools so that it can test a claim instead of reasoning about it. The `MinInt64` claim is one that a single test would have settled.

## Limits

- **One run on three tasks, at temperature 1.0.** Don't generalize from it.
- **Reading only.** DeepSeek had no tools, which makes this review a lower bound on what it could do with them.
- **Not compared with cheaper reviewers.** We didn't test Qwen reviewing its own code, or a fresh Qwen session. Either could find the same defects in minutes, and that's the real competitor.
- **Hidden tests couldn't show a gain.** Qwen's code already passed them all, so the score rests on the baseline's defect list.
- **The baseline is itself one reviewer's list.** It may have missed defects. I tested only DeepSeek's three new claims and the fixed behavior myself, and I sampled the differential's mismatches rather than reading all of them.
- **The second request is part of this protocol.** Without it, two of the three reviews produce no usable list.
