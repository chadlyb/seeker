# TODO

Converter-specific items are in [converter/TODO.md](converter/TODO.md). Server limits are in [server/README.md](server/README.md).

## Imminent

- Hide `/opt/miniconda3` base packages from the agent in SWE-20 task images, then rerun `requests-6028` for a clean result. The `flint` runs may have read the same copy ([review](../../local-llm-eval/eval/results/swe-round1/REVIEW-deepseek-1017-r1.md#4-the-leak-in-the-benchmark-image)).
- Try the server at a 90 GiB cache in a real agent session, then make it the default if it holds ([performance](PERFORMANCE.md)).
- Decide on a ds4 Q2 trial: it needs Command Line Tools and more disk. Its quality looks about equal to ours ([QUALITY.md](QUALITY.md)).
- Run SWE-20 on the FP4 build when the user is ready for an overnight run. It hasn't run on any upgraded build.
- Before sharing this repo with [PAPER.md](PAPER.md): commit today's work, and remove private details such as NAS addresses and user paths from `README.md`, `PLAN.md` and the raw logs.
- Test whether read scheduling can win back speed. Reads take about 36 ms per token on the final build.
- Test quality above 32K tokens, using ds4's 64K and 96K prompts with fresh Fireworks answers.
- Test the two lossy parts left on the FP4 build: the output head at its original BF16, and Engram at its original 8 bits. Neither has been tested since the experts became exact.
- Add `--layer-bits` and the chosen scheme to `converter/README.md`.
- Score ds4's Q2 against the same 1017 answers if we run the trial. Its published scores use older answers.
- Find out why batched and single-token forwards differ ([details](PERFORMANCE.md#batches-dont-match-single-tokens)). It isn't urgent: neither is clearly closer to the API.
- Do a second SWE-20 run. One run can't separate this model from Qwen on pass/fail alone.
- Add these results and the review to `mac-eval/RESULTS-CODING.md` and `TODO.md`.
- Test judgment directly: the same design and code-review prompts for this model and Qwen, read by the user.
- Compare outputs with DeepSeek's official `inference/model.py` (Plan Phase 4). Nothing has checked this yet. The official code's `tilelang` dependency isn't installed, and any install needs approval first.
- Test thinking mode against the real model. It has only passed unit tests with a fake one.

## Known issues

- `N:\ai-models\notes.md` says this model's weights match `old/DeepSeek-V4.1-Flash`, and maps the folder to the original repo. Both are wrong: see the [README](README.md#our-context). The user owns that file.
- The server runs on the reference runtime, not our own (Plan Phase 3).
- Only one conversation stays cached, so subagents and parallel sessions force full prefills.
- Special tokens in message text are tokenized as control tokens, so untrusted text could fake conversation structure.
- `~/deepinfer-smoke/` on the Mac now holds the server too, so its name is out of date.

## Parked

- Our own runtime port, until quality results show how urgent it is.
- A cache-size sweep including 95 GiB, and prompts above 32K tokens.
- A launchd job for the server, and an `m5relay` alias for the eval VM. Only if asked.
- A git remote. Not set up.
- Moving this repo to the Windows VM, per `system-setup/dev_sandboxing_plan.md`, when the work stops needing direct access to the NAS and the Mac.
