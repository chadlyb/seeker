# TODO

Converter-specific items are in [converter/TODO.md](converter/TODO.md). Server limits are in [server/README.md](server/README.md).

## Target

Reach 20–25 tok/s in real decode, with reads still real and no loss of quality. Under the reference runtime, real agent sessions decode at about 15 tok/s with speculative decoding and the speed patches ([results](PERFORMANCE.md#speed-patches)). Under dsnative, replies decode at 19.5 tok/s exact, and at about 22–23 with its optional no-wait mode at +0.1–0.4% NLL ([native/TODO.md](native/TODO.md)).

## Imminent

- Before the next deploy, match the scripts' defaults. `deploy.sh` and `converter/stage.sh` reach the Mac through the SSH alias `mac`, or the alias in `DS_HOST`. `server/run-server.sh` finds `lms` through `LMS`, or on `PATH`. Under launchd `lms` isn't on `PATH`, so set `LMS` in m5ctl's environment, or the check for llmster's loaded models is skipped.

- Check `DEEPINFER_SPEC_BATCH=1` in a real agent session. It is on by default after short tests only ([report](eval/results/custom-go/OVERNIGHT-2026-11-02.md#spec_batch-repeat)).
- Raise the server's default `max_tokens` from 4096, or document it. Terminus-2 sends none, and each response that hits the limit is thrown away. The baseline Go runs lost 74.6 decode minutes this way, and the overnight runs 2.8–22.3 each.
- Run each Go task several times per setting. One run per task at temperature 1.0 gave 3/5 to 5/5 with the same settings, so quality differences between settings can't show ([report](eval/results/custom-go/OVERNIGHT-2026-11-02.md)).
- Log DSpark acceptance per request, to explain slow spots such as 10–20K prompts on the hard pair.
- Try segmented LRU in the real store: about 1 fewer decode miss per token, and about a fifth fewer prefill misses in simulation ([results](PERFORMANCE.md#cache-policies)).
- Check fast sampling and the re-feed repair in real agent sessions: compare decode tok/s with the overnight runs. Both are on by default since 2026-11-08; short tests gave +2.5% and +5–14% ([results](PERFORMANCE.md#partial-accepts-without-a-re-feed)).
- Find out why sampled speculative runs don't repeat with the same seed.
- Find out why the indexer patch alone changes the logits, while the indexer and `async_eval` patches together don't.
- Test a cheaper reviewer in the agent team: a fresh Qwen session, and DeepSeek with tools ([report](eval/results/custom-go/team-qwen-deepseek-r1/REPORT.md)).
- Add the Go results, team test and speed work to [PAPER.md](PAPER.md), and republish if the user wants it.
- Find out why the FP4 build writes so much less text per step. Compare both builds on one fixed agent prompt, and check which is closer to the hosted model's habits.
- Rescore or discount earlier runs that had the image leak. The `flint` runs may have read the same copy ([review](eval/results/swe-round1/REVIEW-deepseek-1017-r1.md#4-the-leak-in-the-benchmark-image)).
- Add `queryset_pickle` and similar wider modules to the review checklist. Hidden tests missed several real regressions.
- Decide on a ds4 Q2 trial: it needs Command Line Tools and more disk. Its quality looks about equal to ours ([QUALITY.md](QUALITY.md)).
- Before sharing this repo with [PAPER.md](PAPER.md): remove private details such as NAS addresses and user paths from `README.md`, `PLAN.md` and the raw logs.
- Test whether read scheduling can win back speed. Reads take about 36 ms per token on the final build.
- Decide on a second drive: a Thunderbolt 5 NVMe enclosure holding a copy of the experts, with reads split across both drives. ArgoDrive gained 13% from one enclosure ([notes](docs/argodrive-reads.md#what-could-transfer)).
- Test quality above 32K tokens, using ds4's 64K and 96K prompts with fresh Fireworks answers.
- Add `--layer-bits` and the chosen scheme to `converter/README.md`.
- Score ds4's Q2 against the same 1017 answers if we run the trial. Its published scores use older answers.
- Find out why batched and single-token forwards differ ([details](PERFORMANCE.md#batches-dont-match-single-tokens)). It isn't urgent: neither is clearly closer to the API.
- Test judgment directly: the same design and code-review prompts for this model and Qwen, read by the user.
- Compare outputs with DeepSeek's official `inference/model.py` (Plan Phase 4). Nothing has checked this yet. The official code's `tilelang` dependency isn't installed, and any install needs approval first.
- Test thinking mode against the real model. It has only passed unit tests with a fake one.

## Known issues

- `N:\ai-models\notes.md` says this model's weights match `old/DeepSeek-V4.1-Flash`, and maps the folder to the original repo. Both are wrong: see the [README](README.md#our-context). The user owns that file.
- The server runs on the reference runtime, not our own (Plan Phase 3).
- Only one conversation stays cached, so subagents and parallel sessions force full prefills.
- Special tokens in message text are tokenized as control tokens, so untrusted text could fake conversation structure.
- `~/deepinfer-smoke/` on the Mac now holds the server too, so its name is out of date.
- `end-task.sh` hasn't run through `context-watch.sh` for real. A test with a stubbed `ssh` passed, after a fix for CRLF lines in the relay log. No SWE-20 run has reached 120K on this server.

## Parked

- Suffix drafting: about 3% at best, because each verified token costs about 45 ms, mostly in reads ([analysis](PERFORMANCE.md#suffix-drafting-about-3-at-best)). Worth another look if a second drive or our own runtime cuts that cost.
- Conversation snapshots: keep parked conversations in RAM or on disk, so that switching doesn't force a full prefill. Our estimate is about 3.2 KB per token of context, not yet measured. [Basalt](https://github.com/jesdga95/basalt/blob/HEAD/docs/changelog/0.1.0.md) restores 100K tokens in about 0.5 s this way.
- A second SWE-20 run on the FP4 build, and one on the paper's scheme with the same cleaned images. Only that can separate the build from chance and from the image change. The FP4 run scored lower on review and wrote less than half the output ([review](eval/results/swe-round1/REVIEW-deepseek-fp4-r1.md)). First close the last leak in `requests-6028`: add the `ensurepip/_bundled/pip-*.whl` files to `SWE_STARTUP_EXTRA` in [eval/queue-swe20.sh](eval/queue-swe20.sh). Both wheels hold the fix.
- A cache-size sweep including 95 GiB, and prompts above 32K tokens.
- A launchd job for the server, and an `m5relay` alias for the eval VM. Only if asked.
- A git remote. Not set up.
- Moving this repo to the Windows VM, per `system-setup/dev_sandboxing_plan.md`, when the work stops needing direct access to the NAS and the Mac.
