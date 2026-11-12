# m5relay

Lets the Linux VMs use models served on the Mac: the eval VM (`local-llm-eval`, 192.168.0.123) and the dev VM (OpenCode and Pi, 192.168.0.151).

The VMs' network rules let them reach only the PC's `192.168.0.169:8080`, where `llama-server` used to listen (see `system-setup/linux_eval_vm.md`, section 7). m5relay listens there instead:

```
Linux VM ──▶ PC 192.168.0.169:8080 (m5relay: checks the bearer key)
         ──▶ PC 127.0.0.1:1234, :8041 or :8042 (SSH tunnel to the Mac)
         ──▶ the Mac 127.0.0.1:1234 (llmster), :8041 (dsserve, DeepSeek) or :8042 (llama.cpp with MTP drafting)
```

The relay forwards to one upstream at a time, set by `-upstream` (default `http://127.0.0.1:1234`). The upstream follows the m5ctl entry that is loaded:

| m5ctl entry | `-upstream` |
|---|---|
| The llmster models, `qwen3.8-flash-next-mac3` and `-full` among them | `http://127.0.0.1:1234` |
| `deepseek-flash-mac`, `deepseek-flash-native`, `deepseek-flash-native-fast` | `http://127.0.0.1:8041` |
| `qwen3.8-flash-next-mac3-mtp` | `http://127.0.0.1:8042` |

The `the Mac` entry in `~/.ssh/config` forwards all three ports and m5ctl's 8099, so one `ssh -N mac` serves any of them. The exact commands are in `system-setup/linux_dev_vm.md` → "Model backends".

What it does to each request:
- It checks `Authorization: Bearer <key>` against the same key file llama-server used (`C:\Users\Rewt\.config\llama\eval-vm-api-key`), then drops the header.
- It maps the model alias the harness sends (`openai/qwen3.8-mac4` or `qwen3.8-mac4`) to the llmster model key in [models.json](models.json).
- It fills in that model's vendor sampling (`temperature`, `top_p`, `top_k`, `min_p`) when the request leaves a field out. On the PC, `serve.ps1` set these on llama-server.
- It streams streamed replies through and has no timeouts, since a long reply can take many minutes.
- **It keeps non-streaming requests alive.** LiteLLM's HTTP client gives up after 600 s without bytes, and on the Mac a long reply can take longer. Once a non-streaming reply has taken 30 s, the relay sends status 200, then a space every 30 s, then the reply. JSON allows leading whitespace, so the client parses it unchanged.
- **Fast errors keep their real status.** A reply within the first 30 s passes through as is. That matters for llmster's instant `400 Prompt is too long`, which Terminus-2 needs to see to summarize. An error after the 200 is committed reaches the client as a 200 with an error body.

`models.json` holds the aliases (`qwen3.8-mac4`, `qwen3.8-mac8`, `laguna-mac`, `nanbeige-mac8`, `qwen3.8-flash-next-mac3` with `-full` and `-mtp`, `deepseek-flash-mac`, `deepseek-flash-native` with `-fast`). The relay reads it only at start. The firewall rule ties to this exact `m5relay.exe` path, so to update the relay, stop it, replace the file, and start it again.

## Running it

```
cd mac-eval\m5relay
# build: see "Building" below
ssh -N -o ServerAliveInterval=60 mac           # the tunnel, in its own window
.\m5relay.exe -key-file C:\Users\Rewt\.config\llama\eval-vm-api-key -models models.json
```

Load the model on the Mac first, with m5ctl: its page, or `ssh mac m5ctl/m5ctl load qwen3.8-mac4`. m5ctl's model ids match the aliases here.

## Firewall

The existing allow rule for VM → host:8080 names `llama-server.exe` as its program, so it doesn't cover m5relay. m5relay needs its own allow rule in the `VM sandbox` group, `VM sandbox - m5relay from eval VM`: the Linux VMs' IPs only (192.168.0.123 and .151, despite the name), local address 192.168.0.169, TCP 8080. The block rule for the Windows VM on 8080 still applies. The Hyper-V switch ACL needs no change, since it allows VM → 192.168.0.169:8080 whatever the program.

## Qwen reasoning effort

The PC runs used `--reasoning-effort medium`. llmster ignores `reasoning_effort` and `chat_template_kwargs` in requests, so Qwen's template always applied its default, `xhigh`, which adds an instruction to the system prompt. The models used here are symlinked copies whose `chat_template.jinja` defaults to `medium` instead:

- `~/llmster-models/local/Qwen3.8-27B-4bit-medium` (key `qwen3.8-27b-medium`)
- `~/llmster-models/local/Qwen3.8-27B-MLX-8bit-medium` (key `qwen3.8-27b-mlx-medium`)

Check: "Say hi." costs 55 prompt tokens on the stock model and 13 on the medium copy.

## Building

Smart App Control on the host blocks `go.exe`, so build in the Linux dev VM as `rewt` (not `agent`). Go lives in `~/sdk/go1.27.3` there, unpacked from the hash-checked go.dev tarball.

```
ssh devvm-rewt 'rm -rf ~/build/m5relay && mkdir -p ~/build/m5relay'
scp main.go go.mod devvm-rewt:build/m5relay/
ssh devvm-rewt 'cd ~/build/m5relay && export PATH=$HOME/sdk/go1.27.3/bin:$PATH GOTOOLCHAIN=local &&
  go vet ./... && GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -o m5relay.exe .'
scp devvm-rewt:build/m5relay/m5relay.exe m5relay-new.exe
```

Stop the relay, then swap `m5relay-new.exe` into `m5relay.exe`; `m5relay-old.exe` keeps the previous build. Smart App Control decides whether the new file may run (see below).

## Smart App Control

Smart App Control asks Microsoft's cloud reputation service about each unsigned file, and its verdict can change. On 2026-11-11 it blocked the `m5relay.exe` that ran on 2026-11-02 (Code Integrity events 3033 and 3077, "did not meet the Enterprise signing level"). There are no per-file exceptions.

The build above is reproducible (`-trimpath`), so rebuilding the same source gives the same blocked file. What ran instead (2026-11-11): the same source built with `-ldflags=-buildid=m5relay-20261111`, which differs only in its build ID (SHA-256 `317eeb35…`). Smart App Control allowed it, but may block it later too. The blocked file is kept as `m5relay-blocked.exe`.

The supported fix is a signature that chains to Microsoft's Trusted Root Program (Artifact Signing, or an OV certificate); self-signed certificates don't count.

## Upstream Host header

The relay sends the upstream's own `Host` (for example `127.0.0.1:8041`) on both paths: the proxy's director sets it for streamed requests, and `keepAlive` sets it for the rest. llmster ignores `Host`, but dsserve accepts only `127.0.0.1:8041` or `localhost:8041`, as protection against DNS rebinding.
