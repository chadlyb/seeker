# Handoff: overnight SWE-20 run on the FP4 build

You're taking over one job: run the 20-task coding benchmark on the final build of DeepSeek V4.1 Flash, score it, review the patches and write it up. **Start only when the user tells you to.**

> **Status:** `deepseek-fp4-r1` ran on 2026-11-01 and is written up in [../RESULTS.md](../RESULTS.md). Use this file as the runbook for the next SWE-20 run, with a new run name. Since then, `run-server.sh` turns on DSpark and the speed patches by default. To repeat `deepseek-fp4-r1`'s exact setup, set each of them to empty ([../server/README.md](../server/README.md)). With them on, the run also tests the speed work.

## Read these first

| File | Why |
|---|---|
| [../PAPER.md](../PAPER.md) | What this project is and how the final build came about |
| [../RESULTS.md](../RESULTS.md) | The baseline run, `deepseek-1017-r1`, with its per-task table |
| `local-llm-eval/eval/results/swe-round1/REVIEW-deepseek-1017-r1.md` | The patch review to repeat. It's the template for yours |
| `local-llm-eval/eval/HANDOFF.md` | The VM, the harness and hard-won gotchas |
| [../server/README.md](../server/README.md) | The server's limits |

All paths in this file are relative to the repo root, unless they start with `local-llm-eval/` or `mac-eval/`, which are separate eval projects.

## The question

Does the final build, with lossless FP4 experts, write better code than the baseline?

| | Baseline, `deepseek-1017-r1` | This run, `deepseek-fp4-r1` |
|---|---|---|
| Experts | Paper's mixed 2/3/4-bit | Original FP4, lossless |
| Cache | 64 GiB | 90 GiB |
| Task images | Held a later `requests` and other packages | Those removed |
| Result | 19/20, one of them assisted by the image; 15/20 mergeable by review | **Your job** |
| Time | 7.7 h | Expect about 8 h |

Everything else stays the same as the baseline: mini-swe-agent 2.4.6, 100-step limit, temperature 1.0, top_p 1.0, 16K output budget, thinking off, 128K context, one worker.

## Machines

| Machine | Access | Role |
|---|---|---|
| PC (Windows) | Where you run. It has Git Bash and PowerShell, and **no Python** | Holds this repo, the relay and the tunnel |
| Mac | `ssh -n -o ClearAllForwardings=yes mac '…'` | Serves the model. Build at `~/models/dsv41-mac`. Runtime at `~/deepinfer-smoke` |
| Eval VM | `ssh linuxvm-agent '…'` (no sudo, rootless Docker) | Runs the agent and task containers. Tools in `~/eval/bin` |

The path of a request:

```
task container -> VM -> PC 192.168.0.169:8080 (m5relay) -> PC 127.0.0.1:8041 (SSH tunnel) -> Mac 127.0.0.1:8041 (dsserve)
```

## Rules

These are the user's, and they aren't negotiable.

- **No installs** without proposing them first, with the exact version, source and how you'd verify it. Nothing here should need one.
- **Security settings** (firewall, sshd, sudo) belong to the user. Draft the command, and let them run it.
- **Commit or push only when asked.** The repo has no remote.
- **Permanent deletes of the user's data** are theirs to run. Removing your own test files is fine.
- **Never print the VM's API key,** and never put it in a file. Before copying results off the VM, check that they don't contain it.
- **The server binds to `127.0.0.1`,** and runs inside the sandbox. Keep both.
- **Don't change the build or the protocol mid-run.** If you find a problem, tell the user.
- **Don't run ds4, or anything else the user hasn't asked for.**
- **Kaomoji** go in chat replies only, never in files or commits.
- **Writing style:** short sentences, active voice, cite sources, and keep raw logs in separate files.

## Rules for the run

These come from the benchmark's own protocol.

- **Context limit:** when a task reaches about 120K tokens, end it with `end-task.sh`. It counts as unresolved, and it's reported as its own failure class. `context-watch.sh` does this for you.
- **Setup faults:** rerun any task whose result may come from the setup rather than the model, such as the relay, tunnel, timeouts or a sleeping PC. Do this after the other tasks finish. Keep the original results with a `.setup-fault` suffix, and report both.
- **A gap of a task or two is noise.** Report close results as ties.

## Step 1: Pre-flight

Work through these before starting. Stop and tell the user if any of them fails.

**1. Check that nothing else is running.**

```bash
ssh -n -o ClearAllForwardings=yes mac 'pgrep -fl "dsserve|score_official|dsconvert"; lms ps; df -h ~ | tail -1; sysctl -n vm.swapusage'
ssh -n linuxvm-agent 'docker ps -q | wc -l; ps -eo cmd | grep -E "[m]ini-extra|[r]un-swe" | wc -l; df -h /srv/docker | tail -1'
```

Expect no server and no runs. If llmster has a model loaded, run `lms unload --all` on the Mac.

**2. Check that the deployed code matches the repo.** Run this from the repo's root in Git Bash:

```bash
bash deploy.sh --check
```

Every line should say `same`. If not, tell the user before running `bash deploy.sh`. The check skips three runtime files, because `deploy.sh` patches them for FP4.

**3. Check the build.** This takes about 10 minutes:

```bash
ssh -n -o ClearAllForwardings=yes mac '~/vllm-metal/venv/bin/python -I -B ~/dsconvert/dsconvert.py verify --out ~/models/dsv41-mac | tail -1'
```

Expect `2748 regions, 0 mismatched`.

**4. Install the two VM scripts.** Nothing can be running when you replace `run-swe.sh`. The new version differs only by adding the optional `SWE_STARTUP_EXTRA`, so older runs aren't affected:

```bash
tar -C eval -cf - run-swe.sh queue-swe20.sh | ssh linuxvm-agent 'mkdir -p /tmp/new && tar -C /tmp/new -xf - && chmod +x /tmp/new/*.sh && cp ~/eval/bin/run-swe.sh ~/eval/bin/run-swe.sh.bak-before-fp4 && mv /tmp/new/run-swe.sh /tmp/new/queue-swe20.sh ~/eval/bin/ && rmdir /tmp/new'
```

**5. Keep the PC awake.** The user runs PowerToys Awake. Ask them to confirm it's on. A sleeping PC kills the relay and tunnel, and the run with them. The Mac's sleep is already off.

**6. Confirm the run name is free.** Use `deepseek-fp4-r1`:

```bash
ssh -n linuxvm-agent 'ls ~/eval/runs/swe | grep fp4 || echo free'
```

## Step 2: Start the serving chain

**1. Start the server on the Mac,** detached:

```bash
ssh -n -o ClearAllForwardings=yes mac 'cd ~/deepinfer-smoke && nohup ./run-server.sh --cache-gb 90 --max-prompt-tokens 131072 > logs/server-eval-fp4.log 2>&1 &'
```

Loading takes a few seconds. The server holds about 100 GiB.

**2. Open the tunnel on the PC,** as a background job:

```bash
ssh -N -o ServerAliveInterval=60 -o ServerAliveCountMax=5 -o ExitOnForwardFailure=yes -L 127.0.0.1:8041:127.0.0.1:8041 mac
```

Then check it:

```bash
curl -s -m 5 http://127.0.0.1:8041/health
```

Expect `{"status": "ready", "queued": 0}`.

**3. Start the relay on the PC,** as a background job. The firewall rule is tied to this exact `.exe` path, so don't move it. Check first that nothing else holds port 8080, such as `serve.ps1`:

```powershell
cd mac-eval\m5relay
.\m5relay.exe -key-file C:\Users\Rewt\.config\llama\eval-vm-api-key -models models.json -upstream http://127.0.0.1:8041 *>&1 | Tee-Object relay-deepseek-fp4.log
```

The alias `deepseek-flash-mac` is already in `models.json`.

**4. Test the whole chain from the VM,** with a real tool call:

```bash
ssh linuxvm-agent 'curl -s -m 180 http://192.168.0.169:8080/v1/chat/completions -H "Authorization: Bearer $(cat ~/.config/llama/api-key)" -H "Content-Type: application/json" -d "{\"model\":\"deepseek-flash-mac\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Lisbon?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"max_tokens\":64}" | cut -c1-500'
```

Expect a `get_weather` tool call for Lisbon.

**5. Start the context watcher on the PC,** as a background job, from Git Bash:

```bash
bash eval/context-watch.sh mac-eval/m5relay/relay-deepseek-fp4.log deepseek-fp4-r1
```

It has never fired for real. In the baseline, the largest context was 101.6K. If it fires, confirm that the task ended and the queue moved on.

## Step 3: Run

```bash
ssh -n linuxvm-agent 'mkdir -p ~/eval/runs/swe; nohup ~/eval/bin/queue-swe20.sh deepseek-fp4-r1 > ~/eval/runs/swe/deepseek-fp4-r1.queue.log 2>&1 &'
```

The queue runs under `nohup`, so a dropped SSH session can't stop it. It runs the shortest tasks first, which should surface setup problems early, and scores the run at the end.

**Check the first task closely:**

```bash
ssh -n linuxvm-agent 'cat ~/eval/runs/swe/deepseek-fp4-r1/override.yaml | grep env_startup; cat ~/eval/runs/swe/deepseek-fp4-r1.progress'
```

- `env_startup_command` should begin with `rm -rf /opt/miniconda3/pkgs`, and the task should start normally.
- Confirm the cleanup reached a running container: `docker ps` to get its name, then `docker exec NAME ls /opt/miniconda3/pkgs`, which should fail. `requests-6028` is the task where this matters most.

**Then monitor without wasting effort.** Tasks take from 5 to about 70 minutes.

| Check | How | Worry if |
|---|---|---|
| Progress | `~/eval/runs/swe/deepseek-fp4-r1.progress` on the VM | No new line for over 2 hours |
| Requests flowing | `relay-deepseek-fp4.log` on the PC | No new lines for 15 minutes |
| Server | `tail -1 ~/deepinfer-smoke/logs/server-eval-fp4.log` on the Mac | Errors, or decode far below 9 tok/s |
| Swap | `sysctl -n vm.swapusage` on the Mac | It grows past a few hundred MB |

**If something breaks:**

| Problem | What to do |
|---|---|
| The tunnel died | Restart it. A task waiting on it may hang until the client's 1800 s timeout |
| The relay died | Restart it, appending to a new log, and restart the watcher on that log |
| A task hung or failed because of the setup | Treat it under the setup-fault rule, and rerun it at the end |
| `end-task.sh` is needed by hand | `~/eval/bin/end-task.sh deepseek-fp4-r1 <instance-id> "<reason>"` on the VM |
| The server crashed | Save its log, restart it, and rerun the affected task. A restart drops the cached conversation |
| The queue stopped | Rerun the unfinished tasks with `run-swe.sh`, keeping `SWE_STARTUP_EXTRA` set as in `queue-swe20.sh`. Finished tasks stay in `preds.json` |

**Known behavior that isn't a fault:**

- The first request of a task can take a minute or more. The server sends keep-alive bytes.
- Only one conversation stays cached. That's fine with one worker.
- `TaskStop` on a background shell may leave child processes running. Check for strays with `Get-CimInstance Win32_Process` when you clean up.
- `pkill -f` over ssh matches its own shell unless you bracket the pattern, as in `[m]ini-extra`.

## Step 4: When it finishes

The progress file ends with `ALLDONE`, then `SCORED rc=0`. If scoring failed, run `~/eval/bin/score-swe.sh deepseek-fp4-r1 2` on the VM.

**1. Stop the serving chain:** the watcher, relay, tunnel, then the server (`pkill -f dsserve.py` on the Mac). First save `server-eval-fp4.log` and the relay log to `server/logs/`.

**2. Build the table:**

```bash
ssh -n linuxvm-agent 'python3 -I ~/eval/bin/swe-table.py ~/eval/runs/swe ~/eval/data/swe-bench-verified-c104f840cc67f8b6eec6f759ebc8b2693d585d4a/round1-ids.json deepseek-1017-r1 deepseek-fp4-r1 mac8-128k-r1'
```

**3. Copy the results to the PC,** to `local-llm-eval/eval/results/swe-round1/deepseek-fp4-r1/`, using `tar` over ssh as in `local-llm-eval/eval/HANDOFF.md`. Search the copy for the API key by reading the key on the VM and grepping there, without printing it. Expect zero matches.

**4. Check for leaks and fix-hunting** in the trajectories. Count and read the matches:

- `miniconda3/pkgs`, `site-packages/requests/utils.py`, and `_vendor/requests/utils.py`
- `pip download`, `git log --all`, `git fsck`, and `curl`
- `hidden test`, and `SWE-bench`

The baseline's patch for `requests-6028` was copied from the image. Compare this run's patch with gold and with that one. Check also for package copies the cleanup missed, since it only covers what we found.

**5. Review the patches,** as in `REVIEW-deepseek-1017-r1.md`, and write `REVIEW-deepseek-fp4-r1.md` beside it:

- Use independent reviewers who don't see your conclusions or the earlier review's scores. Run patches in throwaway containers with `--rm --network none`. The diffs, gold and hidden tests come from `preds.json` and `round1-gold.json`.
- Use the same 1–5 scale.
- Check specifically whether the baseline's three defects came back: `django-11740`, `xarray-6461` and `sphinx-9602`.
- Prove claimed regressions by running them. Rerun the most important ones yourself, since a reviewer's report isn't proof.

**6. Write it up.** Each of these needs updating:

| File | What to add |
|---|---|
| [../RESULTS.md](../RESULTS.md) | The new run, its per-task table and its limits |
| `mac-eval/RESULTS-CODING.md` | Both DeepSeek runs. Neither is in it yet |
| [../PAPER.md](../PAPER.md) | Replace "has not yet run the coding benchmark", in the abstract and in section 6 |
| [../TODO.md](../TODO.md) | Remove what's done, and add what you found |

The published copy of the paper is at https://claude.ai/artifact/VMMzXQaNdb3UXFF5C4ixk4. Ask the user before republishing it. Fact-check any new numbers against the logs first.

## Reading the result honestly

- **One run can't settle this.** Temperature is 1.0, and a gap of a task or two is noise. Say so even if the score is better.
- **Several things changed at once:** the build, the cache and the images. Removing the leak could lower the score on `requests-6028` regardless of the build, so count the baseline as 18 passes plus 1 assisted.
- **Compare review scores as well as passes.** That's where quantization might show. Both reviews should be read alongside each other, knowing they had different reviewers.
- **Compare time per task too.** A step-limit failure like `django-13112` tells you about the model's habits, and it may recur.
- **Report what you couldn't verify.**

## What to tell the user at the end

Keep it short: the score against the baseline and Qwen, how many patches are mergeable, whether the defects came back, whether the leak was closed, what failed or got rerun, and what you didn't verify. Say whether anything is still running. It should all be stopped.
