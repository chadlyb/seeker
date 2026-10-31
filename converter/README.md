# dsconvert: local converter for DeepSeek V4.1 Flash

`dsconvert` turns the FP8 safetensors checkpoint into the build that SSD expert streaming needs. It reads local files only. It never contacts ModelScope, Hugging Face or any other host.

It is a re-implementation of the converter in [DeepInfer-Mac](https://github.com/haoruilee/DeepInfer-Mac) (Apache-2.0) at commit `a4df33c`. The reference code itself never runs. See [ARCHITECTURE.md](ARCHITECTURE.md) for the format and [TODO.md](TODO.md) for open work. [GLOSSARY.md](GLOSSARY.md) defines the terms.

## Where things run

| Piece | Runs on | Why |
|---|---|---|
| `dsconvert.py` | the Mac | It needs MLX, and the build belongs on the Mac's SSD |
| `stage.sh` | The PC, in Git Bash | Only the PC can reach the NAS. It reads the shards and pipes them over SSH |

Why Python and not Go: Smart App Control on the PC blocks the unsigned `go.exe`, and the Mac has no Go. Python also lets the converter call MLX's own `mx.quantize`, so it can't drift from what the runtime reads.

## Requirements

- the Mac, with Python 3.12, `mlx` 0.32.2 and `numpy` 2.3.5. `~/vllm-metal/venv` already has these, so nothing gets installed.
- About 360 GB free on the Mac. `dsconvert` stops below 20 GiB free.
- llmster models unloaded (`lms unload --all`), since MLX needs the GPU.

## Usage

Read `stage.sh` before running it on the PC. It does three things:

```bash
./stage.sh init
```

`init` copies the converter, the small files and the first 4 MiB of each shard (the headers) to the Mac.

```bash
./stage.sh run
```

`run` loops until the build is complete:
- It asks the Mac which shards the next task needs, and copies them.
- It converts every task whose shards are present.
- It deletes staged shards that no remaining task needs.

A rerun skips finished tasks, so you can stop and restart it at any point. `prune` deletes only files named `model-NNNNN-of-NNNNN.safetensors` inside the stage's `shards/` folder.

To work with `dsconvert.py` directly on the Mac:

```bash
python -I dsconvert.py plan --stage ~/models/dsv41-stage --out ~/models/dsv41-mac
python -I dsconvert.py convert --stage ~/models/dsv41-stage --out ~/models/dsv41-mac --only 'globals|L-0|XL-0-0'
python -I dsconvert.py verify --out ~/models/dsv41-mac
```

## Checks

`python -I test_dsconvert.py` runs the unit tests and needs no model files. `python -I check_build.py BUILD_DIR` checks a finished build without its source.

Each conversion also records evidence in the build:
- `manifest.jsonl` holds a sha256 for each written region. `verify` re-hashes them.
- `quality.jsonl` holds error statistics against the source, for one expert per task and a sample of rows per Engram task.

Measured results are in [ARCHITECTURE.md](ARCHITECTURE.md#measured-on-real-data).
