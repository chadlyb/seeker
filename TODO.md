# TODO

Converter-specific items are in [converter/TODO.md](converter/TODO.md). Server limits are in [server/README.md](server/README.md).

## Imminent

- Hide `/opt/miniconda3` base packages from the agent in SWE-20 task images, then rerun `requests-6028` for a clean result. The `flint` runs may have read the same copy ([review](../../local-llm-eval/eval/results/swe-round1/REVIEW-deepseek-1017-r1.md#4-the-leak-in-the-benchmark-image)).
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
