# Handoff: local-LLM coding benchmarks (as of 2026-10-28, ~21:00 UTC)

You're continuing a coding-ability comparison of local LLMs. **Read this file first, then [RESULTS-CODING.md](RESULTS-CODING.md) (all results and findings so far), [PINS.md](PINS.md) (approved data and images) and [HARNESS-PROPOSAL.md](HARNESS-PROPOSAL.md) (the original approved plan).** Speed and context findings per model are in `../SUMMARY.md` and `../DETAILS.md`.

**The user's goal:** an overall read on these models' coding intelligence (1) relative to each other, (2) relative to speed on this hardware ("intelligence per hour"), and (3) relative to frontier or too-large-to-run models. Report accuracy next to time and tokens, compare task by task, call close results ties, and anchor against the published leaderboard results on the same tasks.

## Where things stand

| Step | Status |
|---|---|
| SWE round 1, Qwen3.8 (2 runs × 20) | **Done.** 14/20 and 13/20 (mean 13.5); 16 solved in at least one run. Write-up in RESULTS-CODING.md. |
| SWE round 1, Flint, run 1 | **Done.** 16/20, every submitted patch correct; the 4 misses are all context exhaustion (13112, 15022, matplotlib-25311, sphinx-9602). Write-up in RESULTS-CODING.md. |
| SWE round 1, Flint, run 2 | **Done (2026-10-27).** 16/20 again; 3 misses hit the 100-step limit (13112, 15022, xarray-6461), 1 wrong fix (sphinx-9602). 3.9 h. Combined write-up in RESULTS-CODING.md. |
| SWE round 1, Coder-Next | **Done (2026-10-28).** r1 at 100 steps: 2/20 (17 step-limit). r2 at **250 steps** (user-approved protocol change): 13/20. Write-up in RESULTS-CODING.md. |
| Cross-model analysis, round 1 | **Done (2026-10-28).** In RESULTS-CODING.md: Flint > Qwen likely but not significant (p 0.38–0.69); Coder-Next@250 ≈ Qwen; 40-task round at 250 steps proposed. |
| Published reference results on our 20 tasks | Done (13 models, leaderboard data pinned in PINS.md; table in RESULTS-CODING.md). |
| 12 custom Go tasks | **Done (2026-10-28)** for Flint and Qwen3.8, 1 run each (Harbor + Terminus-2): Qwen 12/12 in 2.8 h, Flint 6/12 in 9.0 h (sign test p 0.03). Write-up in RESULTS-CODING.md. Coder-Next not run on them. |
| Terminal-Bench Core-19 | Later. |

As of 2026-10-30: no model server, no runs, no task containers. The user suspends or shuts down the VM; they start it again.

**Update 2026-10-30: Mac runs, now paused.** `m5relay` can forward the VM to models on the Mac from port 8080; it is stopped now, so the port is free for `serve.ps1`. Only one of them can listen there. Aliases: `qwen3.8-mac4`, `qwen3.8-mac8`, `laguna-mac`, `nanbeige-mac8`. Mac runs are `custom-mac4-r1`, `custom-laguna-r1` and later in `~/eval/runs/tb/`. Queue, incidents and results: `C:UsersRewtDocumentsimac-evalTODO.md` and `README.md`. A new firewall rule for the relay is listed in `system-setuplinux_eval_vm.md`, section 7.2.

## The user's rules (non-negotiable)

- **Install policy:** every install (package, binary, tool, Docker image or dataset not already approved) is **proposed first**, with the exact version, official source and how it'll be verified (hash, signature, digest), and only done after the user says yes. Policy: `C:\Users\Rewt\Documents\ai\system-setup\dev_sandboxing_plan.md`.
- **Already approved:** the three harness venvs as installed; the 20 SWE tasks and their image digests; both SWE dataset revisions; the leaderboard per-task files at commit `92c5a4f1`; `golang:1.27-bookworm` by digest; Terminal-Bench task images and downloads inside task containers (task content only; record digests); the Core-19 task list. All in PINS.md.
- **Needs approval:** anything else, in particular any new Python package or version change; Harbor's `claude-code` agent (installs Claude Code in containers and exposes the API key; rotate the key after each run); new model downloads (e.g. Nanbeige IQ3); anything touching host or VM security settings (the user runs those, elevated; you draft and explain).
- **Never:** `--upload` to Harbor, log in to Harbor Hub, `sb-cli`, real credentials in the VM, or turning off the wrappers' telemetry settings.
- **The context-exhaustion rule (user-approved, apply without asking):** when a task's context reaches ~60K of a 64K window (~120K of 128K), end it: `~/eval/bin/end-task.sh <run> <instance-id> "<reason>"`, then restart the same run-swe.sh command (finished tasks are skipped). It counts as unresolved, reported as its own failure class.
- Answer questions when asked; don't start work the user didn't ask for. Confirm big or irreversible steps first. Kaomoji in chat replies only, never in files.

## Machines

| | Host (Windows 11, "OMEGA") | Eval VM (Ubuntu 26.04, Hyper-V "Ubuntu Eval VM") |
|---|---|---|
| Address | 192.168.0.169 | 192.168.0.123 |
| Access | You run here (no admin) | `ssh linuxvm-agent` (user `agent`, no sudo, rootless Docker). Admin `ssh linuxvm-rewt`: sudo is the user's only. |
| Role | Serves models: llama-server on `192.168.0.169:8080` with an API key | Runs harnesses and task containers |

- **VM start/stop:** Hyper-V needs admin, so the user does it (Hyper-V Manager, or elevated `Start-VM -Name 'Ubuntu Eval VM'`). After it starts, check `ssh linuxvm-agent 'docker info --format "{{.SecurityOptions}}"'` and `pwsh -File serve.ps1 -Status`.
- **Network isolation** (details in `system-setup\linux_eval_vm.md`): the VM reaches the internet and host:8080 only, enforced by a Hyper-V switch ACL the guest can't change, plus ufw and host firewall rules. **Since 2026-10-26, rules 100 (VM→host:8080) and 95 (host SSH) have a 3600 s idle timeout** (the default 255 s was dropping long model replies). Re-verified afterwards.
- **API key:** host `C:\Users\Rewt\.config\llama\eval-vm-api-key`, VM `~/.config/llama/api-key`. Never print it. Check copied results don't contain it.
- **VM disk:** `/srv/docker` has ~900 GB free; 20 SWE images (~47 GB), the Go image and 12 Go task images are present.

## What's built (in this folder unless noted)

| File | Runs on | Does |
|---|---|---|
| `serve.ps1` | Host | `pwsh -File serve.ps1 -Model <name>` / `-Stop` / `-Status`. Each model's settings, including vendor sampling for Qwen3.8 and Flint. Uses the firewall-allowed `llama-server.exe` (backend **2.64.0**). Warns on gross spill (shared GPU memory > 1 GB) and when free VRAM after load is < 600 MiB. |
| `vm/run-swe.sh` | VM `~/eval/bin/` | `run-swe.sh <model> <run> "<id regex>" [max_out] [temp] [step_limit]`: mini-swe-agent 2.4.6, no network in task containers, git-history cleanup, step limit 100 by default (250 = leaderboard), client timeout 1800 s. Install changes as a new file + `mv`: a running sh reads the script as it goes. |
| `vm/score-swe.sh` | VM | `score-swe.sh <run>`: swebench 5.0.2 scoring of `<run>/preds.json` |
| `vm/end-task.sh` | VM | Ends one task under the context rule (stops runner + container, records an empty patch, drops never-run entries, writes MANUAL-NOTES.txt) |
| `vm/pull-approved.sh` | VM | Pulls approved SWE images by digest (all 20 present) |
| `vm/swe-table.py` | VM | Per-task table (result, steps, minutes) for runs: `python3 -I ~/eval/bin/swe-table.py ~/eval/runs/swe <round1-ids.json> <run>...` |
| `vm/swe-analysis.py` | VM | Cross-model analysis: per-task scores vs published difficulty, paired bootstrap / sign / McNemar tests, tokens and log spans. Model groups are set in the script. `python3 -I ~/eval/bin/swe-analysis.py ~/eval/runs/swe <round1-ids.json> ~/eval/data/leaderboard-92c5a4f1` |
| `vm/fetch-leaderboard.sh`, `vm/leaderboard-subset.py` | VM | Pinned leaderboard download (done) and its summary on our 20 tasks |
| `vm/validate-tasks.sh` | VM | Validates Harbor-format tasks: hidden tests fail on the starter, pass after the reference |
| `vm/run-tb.sh` | VM | `[TASKS=<dir>] run-tb.sh <model> <run> <ctx> <max_out> <temp> <timeout-mult> <task>...`: Harbor + Terminus-2 on Terminal-Bench tasks, or on the custom Go run copies with `TASKS=$HOME/eval/custom-tasks-run/go`. Skips tasks that already have a job folder; terminal recording off. Results in `~/eval/runs/tb/<run>/`. |
| `vm/build-run-images.sh` | VM | Builds `custom-go/<task>:run` = `:validate` + tmux 3.3a-3 (approved packages; image IDs in PINS.md) |
| `vm/prep-custom-run.sh` | VM | Writes the run copies in `~/eval/custom-tasks-run/go/`: `docker_image` set to the `:run` image, `allow_internet` removed, and a task-level compose file with `network_mode: none` (avoids Harbor's unapproved egress sidecar) |
| `vm/tb-table.py` | VM | Per-task table for Harbor runs: reward, hidden tests passed, agent minutes, output tokens, summarizations, exception |
| `../bench/bench.ps1` | Host | Speed/context sweeps on 127.0.0.1:8090 (`-ServerExe` picks the binary) |
| `custom-tasks/go/` | — | 12 original Go tasks (Harbor format) + README |

Results: VM `~/eval/runs/swe/<run>/` and `~/eval/runs/tb/<run>/`; host copies in `results/swe-round1/` (all 6 round-1 runs) and `results/custom-go/` (oracle, Flint, Qwen, and the set-aside trial).

## How to run the next SWE run (the pattern that worked)

Host, in this folder. Start the model, then run the loop in the background (keepalives matter), plus the context watch:

```powershell
pwsh -File serve.ps1 -Model flint        # check: "Ready ...", no warnings
```

```powershell
# background loop (one or more runs, scored after each)
$o = @('-o','ServerAliveInterval=60','-o','ServerAliveCountMax=5'); $re = '^(django__django-11740|sphinx-doc__sphinx-8621|django__django-13512|pytest-dev__pytest-7490|django__django-11999|sphinx-doc__sphinx-9602|django__django-17029|django__django-15851|matplotlib__matplotlib-25311|django__django-11299|astropy__astropy-13453|sympy__sympy-12096|django__django-15741|psf__requests-6028|django__django-15161|django__django-14787|django__django-15022|django__django-13112|pytest-dev__pytest-10081|pydata__xarray-6461)$'; foreach ($r in 'flint-r2') { "===== $r start $(Get-Date -Format s)"; ssh @o linuxvm-agent "~/eval/bin/run-swe.sh flint $r '$re' 32768 1.0" 2>&1 | Select-Object -Last 8; "===== $r score $(Get-Date -Format s)"; ssh @o linuxvm-agent "~/eval/bin/score-swe.sh $r" 2>&1 | Select-Object -Last 10 }
```

```powershell
# background context watch: exits when a request ends with >= 120000 tokens of context (60000 for 64K models)
$log=(Get-Content .server.json -Raw | ConvertFrom-Json).log; $seen=(Get-Content $log).Count; while ($true) { Start-Sleep 30; $all = Get-Content $log; if ($all.Count -le $seen) { continue }; $new = $all[$seen..($all.Count-1)]; $seen = $all.Count; foreach ($l in $new) { if ($l -match 'stop processing: n_tokens = (\d+)' -and [int]$matches[1] -ge 120000) { "context reached $($matches[1])"; exit 0 } } }
```

When the watch fires: stop the background loop first (otherwise it moves on), find the task (`docker ps` in the VM), run `end-task.sh`, restart the loop and the watch. A single step can overshoot the line (one jumped to 128.2K).

After a model's runs: `serve.ps1 -Stop`; copy results (`ssh linuxvm-agent 'cd ~/eval/runs/swe && tar czf /tmp/x.tgz <runs>'`, scp, extract into `results/swe-round1/`, delete the tgz in the VM) and grep the copy for the key; table with `swe-table.py`; write up in RESULTS-CODING.md.

## Per-model settings

| Model | Served as | SWE max_out / temp | Sampling (on the server) | Notes |
|---|---|---|---|---|
| `qwen3.8` | 64K, KV q4_0, MTP (draft ubatch 128), reasoning effort medium | 16384 / 1.0 | temp 1.0, top_p 0.95, top_k 20, min_p 0 (model card) | ~200–400 MiB VRAM headroom: close GPU-heavy apps first. Context watch at 60000. |
| `flint` | 128K, KV q4_0, 27/49 expert layers on CPU, ubatch 2048 | 32768 / 1.0 | temp 1.0, top_p 0.95, top_k 20, min_p 0 (RecursiveSI/flint card) | ~2.3 GiB headroom, ~43–60 tok/s. Reasoning content is kept in history (verified). Context watch at 120000. |
| `coder-next` | 128K, KV q8_0, 39/48 expert layers on CPU, ubatch 2048 | 16384 / 1.0 | temp 1.0, top_p 0.95, top_k 40, min_p 0 (Qwen/Qwen3-Coder-Next card + generation_config.json; approved 2026-10-27) | Non-thinking. Check VRAM headroom at load. Context watch at 120000. |
| `laguna-s` | — | — | — | Blocked: corrupts backslashes in tool calls; needs a newer GGUF/backend (approval). |

## Next steps

1. **User starts the VM**; check Docker and `serve.ps1 -Status`.
2. **Flint run 2:** `serve.ps1 -Model flint`, the loop above with `flint-r2`, the 120K watch. Score, stop, copy, table. Write up Flint next to Qwen in RESULTS-CODING.md (per-task table with steps/minutes, failure classes, comparison with Qwen and with the published models).
3. **Coder-Next:** look up the vendor's sampling settings and propose them to the user first; then 2 runs the same way (`coder-r1`, `coder-r2`; 120K watch).
4. **Analysis** in RESULTS-CODING.md: models × runs per task; paired comparison (McNemar or bootstrap); call close results ties; intelligence per hour (solved tasks vs wall time and tokens); anchor against the leaderboard table. Suggest 40 tasks where two models stay close (new task images need digests resolved and approved first).
5. **Custom Go tasks:** done for Flint and Qwen. Possible follow-ups (ask first): a second run each, Coder-Next, or a frontier reference run to anchor the set. Pattern: run under `nohup` in the VM (`nohup sh -c "TASKS=... run-tb.sh ...; echo ALLDONE >> <run>/console.log" &`) so a dropped ssh can't stop it.
6. **Maybe:** rerun the context-exhausted tasks with automatic context compaction (the user is interested).
7. **Later:** Terminal-Bench Core-19 (fetch the other 17 tasks with `fetch_hf_tasks.py` at `3e235dff…`; pass@1, ×4 timeout; a weekend per model).

## Gotchas found the hard way

- **Idle host↔VM connections:** fixed with the 3600 s ACL idle timeout, but still use SSH keepalives for long jobs. Before the fix, a hung SSH session also got the VM runner killed by SIGHUP mid-run (a task then appears in preds.json with `model_patch: null`; `end-task.sh` and a rerun clean that up).
- **Qwen3.8's long-context slowdown** depends on desktop VRAM use (see RESULTS-CODING.md). Shared GPU memory is not a spill signal.
- **Host sleep kills in-flight model requests.** The agent then waits on a dead connection while llama-server sits idle. Keep the host awake during runs (the Claude app's keep-awake hold); if it slept, check llama-server CPU and the trajectory's last write, stop the stuck trial, set it aside and rerun it.
- **Docker BuildKit's incremental context sync** once gave one task image another task's same-size, same-mtime file. Build custom task images from a tar stream (`tar -C environment -cf - . | docker build -`).
- **`pkill -f <pattern>` over ssh matches its own shell** if the pattern appears in the command; use a bracket (`[m]ini-extra`) as `end-task.sh` does.
- **PowerShell variables are case-insensitive:** a `-Server` parameter would clobber a `$server` variable (bench.ps1's is `-ServerExe`).
- **Non-interactive ssh doesn't put `~/.local/bin` on PATH**; quoting Python through `ssh '...'` breaks on quotes: put scripts in files, scp them, strip CRLF.
- **mini-swe-agent's `--subset` folder must hold only the parquet file**; **swebench 5.x scores only the newer dataset format** (`verified.jsonl`, rev `78f471bf`).
- **llmster's backend is now 2.65.0**, but serve.ps1 and the host firewall rule use **2.64.0** (still installed). Moving needs `system-setup\host-vm-firewall.ps1 -Program <new path> -Apply` by the user.
- **LiteLLM 1.107.0 was compromised (2026-10-21);** the venvs use **1.103.2**. Don't upgrade. Its "custom pricing"/"Provider List" warnings are harmless.
- **No Python on the host.** Parse files in the VM (`python3 -I`), or stream them over ssh.
