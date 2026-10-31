# TODO

Converter-specific items are in [converter/TODO.md](converter/TODO.md). Server limits are in [server/README.md](server/README.md).

## Imminent

- Measure quality on real work: a few `mac-eval` probes and a handful of coding tasks through [dsserve](server/README.md).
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
