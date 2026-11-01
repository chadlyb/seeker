# m5relay

Lets the Linux eval VM (`local-llm-eval`) use models served on the Mac.

The VM's network rules let it reach only the PC's `192.168.0.169:8080`, where `llama-server` used to listen (see `system-setup/linux_eval_vm.md`, section 7). m5relay listens there instead:

```
eval VM ──▶ PC 192.168.0.169:8080 (m5relay: checks the bearer key)
        ──▶ PC 127.0.0.1:1234 (SSH tunnel, `ssh -N mac`)
        ──▶ the Mac 127.0.0.1:1234 (llmster, oMLX engine)
```

What it does to each request:
- It checks `Authorization: Bearer <key>` against the same key file llama-server used (`C:\Users\Rewt\.config\llama\eval-vm-api-key`), then drops the header.
- It maps the model alias the harness sends (`openai/qwen3.8-mac4` or `qwen3.8-mac4`) to the llmster model key in [models.json](models.json).
- It fills in that model's vendor sampling (`temperature`, `top_p`, `top_k`, `min_p`) when the request leaves a field out. On the PC, `serve.ps1` set these on llama-server.
- It streams streamed replies through and has no timeouts, since a long reply can take many minutes.
- **It keeps non-streaming requests alive.** LiteLLM's HTTP client gives up after 600 s without bytes, and on the Mac a long reply can take longer. Once a non-streaming reply has taken 30 s, the relay sends status 200, then a space every 30 s, then the reply. JSON allows leading whitespace, so the client parses it unchanged.
- **Fast errors keep their real status.** A reply within the first 30 s passes through as is. That matters for llmster's instant `400 Prompt is too long`, which Terminus-2 needs to see to summarize. An error after the 200 is committed reaches the client as a 200 with an error body.

`models.json` holds the aliases (`qwen3.8-mac4`, `qwen3.8-mac8`, `laguna-mac`, `nanbeige-mac8`). The relay reads it only at start. The firewall rule ties to this exact `m5relay.exe` path, so to update the relay, stop it, replace the file, and start it again.

## Running it

```
cd mac-eval\m5relay
go build -o m5relay.exe .
ssh -N -o ServerAliveInterval=60 mac           # the tunnel, in its own window
.\m5relay.exe -key-file C:\Users\Rewt\.config\llama\eval-vm-api-key -models models.json
```

Load the model on the Mac first, for example `ssh mac lms load qwen3.8-27b-medium -c 65536 --parallel 1 -y`.

## Firewall

The existing allow rule for VM → host:8080 names `llama-server.exe` as its program, so it doesn't cover m5relay. m5relay needs its own allow rule in the `VM sandbox` group, with the same scope: eval VM IP only, local address 192.168.0.169, TCP 8080. The block rule for the Windows VM on 8080 still applies. The Hyper-V switch ACL needs no change, since it allows VM → 192.168.0.169:8080 whatever the program.

## Qwen reasoning effort

The PC runs used `--reasoning-effort medium`. llmster ignores `reasoning_effort` and `chat_template_kwargs` in requests, so Qwen's template always applied its default, `xhigh`, which adds an instruction to the system prompt. The models used here are symlinked copies whose `chat_template.jinja` defaults to `medium` instead:

- `~/llmster-models/local/Qwen3.8-27B-4bit-medium` (key `qwen3.8-27b-medium`)
- `~/llmster-models/local/Qwen3.8-27B-MLX-8bit-medium` (key `qwen3.8-27b-mlx-medium`)

Check: "Say hi." costs 55 prompt tokens on the stock model and 13 on the medium copy.
