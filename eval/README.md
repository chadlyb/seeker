# Evaluation material

This folder holds what you need to read, repeat or challenge the coding and quality results. Most of it is a copy from the wider evaluation workspace at `C:\Users\Rewt\Documents\ai\`, so the originals may move ahead of these copies.

| Path | What it is | Copied from |
|---|---|---|
| [results/swe-round1/](results/swe-round1/) | Both DeepSeek SWE-20 runs, their patch reviews and the gold patches | `local-llm-eval/eval/results/swe-round1/` |
| [results/custom-go/](results/custom-go/) | DeepSeek runs on the custom Go tasks, with reviews and rebuilt code, the [speed comparison runs](results/custom-go/OVERNIGHT-2026-11-02.md), and the [agent team test](results/custom-go/team-qwen-deepseek-r1/REPORT.md) | Written here |
| [custom-tasks/go/](custom-tasks/go/README.md) | The 12 Go tasks, including hidden tests and reference solutions | `local-llm-eval/eval/custom-tasks/go/` |
| [harness/HANDOFF.md](harness/HANDOFF.md) | How the VM and harnesses work, with known gotchas | `local-llm-eval/eval/HANDOFF.md` |
| [harness/PINS.md](harness/PINS.md) | Pinned images, tools and datasets | `local-llm-eval/eval/PINS.md` |
| [harness/vm/](harness/vm/) | VM scripts for running and scoring tasks | `local-llm-eval/eval/vm/` |
| [quality-answers/fw/](quality-answers/fw/) | Fireworks answer sets that the quality scores use | `~/deepinfer-smoke/quality/fw/` on the Mac |
| [../tools/m5relay/](../tools/m5relay/README.md) | The relay between the VM and the Mac, source only | `mac-eval/m5relay/` |
| [../tools/m5probe/](../tools/m5probe/) | The server probe and its past results, source only | `mac-eval/m5probe/` |

The scripts directly in this folder are the ones the DeepSeek runs used. `harness/vm/run-swe.sh` is the earlier general version, and the VM holds the live copies under `~/eval/bin/`. [overnight-2026-11-02.sh](overnight-2026-11-02.sh) is a PC-side queue that restarts the server before each Go run. It's a good template for comparing server settings.

[OVERNIGHT-HANDOFF.md](OVERNIGHT-HANDOFF.md) is the runbook for a SWE-20 run, written for `deepseek-fp4-r1`. That run is done ([RESULTS.md](../RESULTS.md)). The runbook still serves for the next one.

## Things to know

- **Hidden tests sit in `custom-tasks/`.** Don't show that folder to an agent under test. The same goes for `round1-gold.json`.
- **Use the original relay binary.** The PC's firewall rule is tied to the original `m5relay.exe` build in `mac-eval`, so that's the one to run. A build from `tools/m5relay/` needs its own rule.
- **The comparison table stays outside this repo.** `mac-eval/RESULTS-CODING.md` compares every model in the lab, so we keep one copy of it.
- **Answer sets are one sample.** Compare scores only within one set. See [../QUALITY.md](../QUALITY.md).
