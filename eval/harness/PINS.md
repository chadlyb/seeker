# Pinned data and images for approval (2026-10-26)

Resolved without pulling any image or running anything from these sources. Machine-readable copies: [pins/round1-ids.json](pins/round1-ids.json), [pins/round1-images.json](pins/round1-images.json).

## Datasets

| Dataset | Pinned revision (commit) | Last changed | Content | Verification |
|---|---|---|---|---|
| `princeton-nlp/SWE-bench_Verified` | `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` | 2025-02-18 | 500 tasks, one 2.1 MB parquet file | **Downloaded** to the VM (`~/eval/data/swe-bench-verified-c104f840…/test.parquet`). SHA-256 `a45b1fe4e2f0c839…9e6dcd` matches Hugging Face's published LFS hash. |
| `harborframework/terminal-bench-2.1` | `3e235dff6880252a587fa479c09bcb1e16edf2eb` | 2026-09-14 | 89 tasks; all 19 Core-19 tasks present | Not downloaded yet. It will be fetched at this exact revision, and each file checked against Hugging Face's listed hashes. |

### Pending approval: newer SWE-bench Verified revision, for scoring (found 2026-10-26)

**swebench 5.x scores only the newer dataset format.** Each row must carry `image`, `log_parser`, `eval_type` and `eval_script`. The pinned `princeton-nlp` revision (Feb 2025) predates those fields. The SWE-bench team publishes the new format as **`SWE-bench/SWE-bench_Verified`**:

| | |
|---|---|
| Revision | `78f471bf655a3137b2e8a75af1501690ec009ec3` (2026-08-16) |
| File | `data/test-00000-of-00001.parquet`, 6.3 MB, SHA-256 `030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25`, matching Hugging Face's LFS hash. Downloaded to the VM; not yet used. |
| Compared with the approved revision | The same 500 instance IDs. `problem_statement`, `base_commit`, `patch`, `test_patch` and `version` are identical in all 500. FAIL_TO_PASS is identical in content (stored as a list, not JSON text). PASS_TO_PASS differs in only 2 tasks (`astropy__astropy-7606`, `django__django-10097`), neither in our 20. |
| Images it names | Exactly the approved official images (`swebench/sweb.eval.x86_64.<id>:latest`), which resolve locally to the approved digests |

Agent runs keep using the approved revision, which mini-swe-agent reads fine. Only scoring needs the new file.

### Terminal-Bench task images (the approved exception), as pulled

Harbor pulled the prebuilt images the tasks name instead of building them:

| Task | Image | Digest |
|---|---|---|
| regex-log | `alexgshaw/regex-log:20251031` | `sha256:90101b2e815323a8da20528a1439bebc407eb9761c9c68a3d557730856c878e9` |
| openssl-selfsigned-cert | `alexgshaw/openssl-selfsigned-cert:20251031` | `sha256:4c948a4e630af2435ae0a19108fc0814a946ac2fa29a512469e0fc77b38c8c12` |

Each task's scoring script (`tests/test.sh`) runs `apt-get install curl` and **`curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh`** inside the task container, then installs `pytest==8.4.1` with uvx. That's unpinned code running inside the throwaway container, which is what the exception covers.

## SWE-bench round 1: 20 tasks

Chosen with `random.Random(20261026).sample(sorted(all 500 ids), 20)` by [pick_swe_tasks.py](pick_swe_tasks.py). The mix: Django 11, Sphinx 2, pytest 2, and one each from matplotlib, astropy, sympy, requests and xarray. By the dataset's own rating, 11 are "<15 min" fixes and 9 are "15 min – 1 hour".

Images are the **SWE-bench team's official ones** on Docker Hub (`docker.io/swebench/sweb.eval.x86_64.<id>`, with `__` written as `_1776_`). Those are the names mini-swe-agent and the scoring harness expect, so no re-tagging is needed. They'll be pulled **by digest**:

| # | Task | Rating | Digest | Compressed |
|---|---|---|---|---|
| 1 | django__django-11740 | 15m–1h | `sha256:6a057a8a78fefed32c70c306c4843a12a9a83147a75e20a523d2fa7bdca392f4` | 1,153 MB |
| 2 | sphinx-doc__sphinx-8621 | <15m | `sha256:6920990997f285a23170dfb17f61f14f80ce31f608b9f061d1bdc3a32aec983a` | 1,094 MB |
| 3 | django__django-13512 | <15m | `sha256:730eab5b64c03ed8e8c94064da483db36fbd79d2465ffa98809acc6282bcfd82` | 1,159 MB |
| 4 | pytest-dev__pytest-7490 | 15m–1h | `sha256:9e10d2e75d41e6f6325949d19d6a8a033d1f5d5fd6d4ce53ad483eb8951a417f` | 1,027 MB |
| 5 | django__django-11999 | 15m–1h | `sha256:3c7e7f035f611b17f2093ee6409364bc28cce8b9bac266b9590db762d197607e` | 1,154 MB |
| 6 | sphinx-doc__sphinx-9602 | 15m–1h | `sha256:6e74f436abd59301ea0f4c01560fb3dc23a0c7d1c38cc14e24609401e172a3cb` | 1,101 MB |
| 7 | django__django-17029 | <15m | `sha256:07705efc703543ceb749dcd2ccb2dc07a34af78b99e29f4b283ab0bed607582f` | 1,243 MB |
| 8 | django__django-15851 | <15m | `sha256:aa80884e053cf1a238df7c4ceec43e4e07929547f658278bd3c3154f0ef8bc90` | 1,213 MB |
| 9 | matplotlib__matplotlib-25311 | <15m | `sha256:3e08e93c4788b52c21ed959dc401e62e5dd6d95f52b92a389018a36b8f1e3142` | 3,146 MB |
| 10 | django__django-11299 | <15m | `sha256:e43ae327b6a8ee64f9bc09c17c0c919ff1ea381fcf69404f32914607daea9590` | 1,152 MB |
| 11 | astropy__astropy-13453 | 15m–1h | `sha256:466329fbdcabb164b2fd24ae50a32f456366e53d29bee24899a604d0cab272d3` | 1,134 MB |
| 12 | sympy__sympy-12096 | <15m | `sha256:278dcceabbf7775dee7ee59434fd829e857d5476ac9e547fe9f9f204b2c3f4fe` | 1,062 MB |
| 13 | django__django-15741 | <15m | `sha256:384224d214a356d06be660e58db19118fcc51fb5d5b8fea45d756ad1c1a8711e` | 1,212 MB |
| 14 | psf__requests-6028 | 15m–1h | `sha256:639088346355ea7076bc6faf2eadb23b1e1f1ed4f34b291e843061b2fc87cbe2` | 1,026 MB |
| 15 | django__django-15161 | 15m–1h | `sha256:e5dc48b0c810feeed9bcc4a979bcc60fbe662d85a24d9c2a6573d5a28bbc012f` | 1,209 MB |
| 16 | django__django-14787 | <15m | `sha256:036744f84b6f7323ef6c4cd39aac71778ef8d0ac44ce961cbe19277e529e6626` | 1,208 MB |
| 17 | django__django-15022 | 15m–1h | `sha256:19a5af2d7f145ba22af3bc8513bc753a31637680daff3d0d973f4017c6a312a4` | 1,208 MB |
| 18 | django__django-13112 | <15m | `sha256:a5e22b373f35ce538ae14aa9b2eb2c6552379ff97a560128270e45e18984eaf1` | 1,157 MB |
| 19 | pytest-dev__pytest-10081 | <15m | `sha256:58951c0d236ade36cd508d48e87819c488ed28c60abda963f8d4df99d89c030c` | 1,029 MB |
| 20 | pydata__xarray-6461 | <15m | `sha256:88efae745c9629cc34677c9ff042a8a488c97aae47b915799c4efad2ab603632` | 1,921 MB |

The total is 25.6 GB compressed; less on disk, because the images share base layers. The VM's Docker disk has 956 GB free.

**The alternative, not chosen:** Epoch's slimmed copies on `ghcr.io/epoch-research/` are about 6× smaller, but they're a third-party rebuild and need re-tagging. The official images keep the trust chain shorter, and disk isn't a constraint.

## Reference results: SWE-bench leaderboard, per task (approved and downloaded 2026-10-26)

Published per-task results of other models run with mini-swe-agent v2.x on SWE-bench Verified, for comparison on our 20 tasks. Data only; nothing is run.

- **Source:** [SWE-bench/experiments](https://github.com/SWE-bench/experiments), `evaluation/verified/<entry>/`, at commit **`92c5a4f1cfe7a81345db140f055dc57b535b2f58`** (2026-09-01), downloaded from `raw.githubusercontent.com` at that commit.
- **Files:** `per_instance_details.json` (resolved, API calls and cost for each task) and `metadata.yaml` for each entry. 26 files, 13 entries.
- **Verified:** each file's git blob hash matched the hash GitHub lists for it at that commit ([vm/fetch-leaderboard.sh](vm/fetch-leaderboard.sh)). SHA-256 below.
- **In the VM:** `~/eval/data/leaderboard-92c5a4f1/`. Summarized by [vm/leaderboard-subset.py](vm/leaderboard-subset.py).
- **Approved but not usable:** `20260219_mini-v2.0.0_gpt-5-2-codex` has no per-task file at this commit (only `metadata.yaml`), so it was skipped.
- **Known data problems:**
  - `gemini-3-pro-high`: `metadata.yaml` says 69.6% resolved, but every entry in its per-task file says `false`. It's left out of the per-task comparison.
  - `gemini-3-5-flash` covers 441 of the 500 tasks; two of ours (matplotlib-25311, xarray-6461) are missing.

| SHA-256 | File |
|---|---|
| `4104e3cf041d57048ac22bf1ffc0805b154a064dfcbb1c0666647e4613008533` | 20260217_mini-v2.0.0_claude-4-5-haiku-high/per_instance_details.json |
| `bac88a3b1c50cbf8784fe98070fa77e0dd8f2b2809e0b9bee9fb1ed8779cf868` | 20260217_mini-v2.0.0_claude-4-5-haiku-high/metadata.yaml |
| `e9657d90a145b9b22db233eb8a796d978ef9f8ecb9434570d0d599a635831907` | 20260217_mini-v2.0.0_claude-4-5-opus-high/per_instance_details.json |
| `65f42343f076d47de2b7fe175469bea9123ea61d033c67bb9c3bbc5f9a508f3f` | 20260217_mini-v2.0.0_claude-4-5-opus-high/metadata.yaml |
| `c7f61049937deafa6327e0d5f17c0baf482751388530530bb9f5d53ce0fbf7cc` | 20260217_mini-v2.0.0_claude-4-5-sonnet-high/per_instance_details.json |
| `a158a82473a28ec37c2639d5d309dbba23cd4f75d22763c9b5e67b4b5830d308` | 20260217_mini-v2.0.0_claude-4-5-sonnet-high/metadata.yaml |
| `c669276c9b7c23ffe967df0d7cc9f1f6406001ae02095761ddb2ac067103430d` | 20260217_mini-v2.0.0_claude-4-6-opus/per_instance_details.json |
| `57c9de0e30a7299338f659f0526e8e6bceb6e4e59e7c5a533528f3b7c3017264` | 20260217_mini-v2.0.0_claude-4-6-opus/metadata.yaml |
| `5eeebd0aa53aa6234f36380d14141597f7776b32b0ba1a020dc2abaf005b50c1` | 20260217_mini-v2.0.0_deepseek-3-2-high/per_instance_details.json |
| `cc7f67a07a5059e6cd884ef5d000d25b6284845d4bb09253636a885af58cff43` | 20260217_mini-v2.0.0_deepseek-3-2-high/metadata.yaml |
| `6e49e555537839726c02dbbefd45cdf63bbed8c138eaf349d783381ca0716e33` | 20260217_mini-v2.0.0_gemini-3-flash-high/per_instance_details.json |
| `1f0567e39e292e9216cb669def83e6f6a9bd02ee3d9731c4f23cad13ac42816b` | 20260217_mini-v2.0.0_gemini-3-flash-high/metadata.yaml |
| `cd139949a7a4044709f28d628c0a6ae9861da3e334033ae736a92a44d1d0a57c` | 20260217_mini-v2.0.0_glm-5-high/per_instance_details.json |
| `51caca169f8ea93795ea15d67cdb3c78740612dbc4040a5d30cbf65e0d660013` | 20260217_mini-v2.0.0_glm-5-high/metadata.yaml |
| `8bac088fcc87374906a207a3cf93e25df715546ace895b3a588cc075f6353fd1` | 20260217_mini-v2.0.0_gpt-5-2-high/per_instance_details.json |
| `969a7c91b351fd0ac9ce47fddec706a9babbc15a84bc2022dd6f138461858d75` | 20260217_mini-v2.0.0_gpt-5-2-high/metadata.yaml |
| `b98b3f03cf9fbcf0eaa878ccde6d34a72483149ceb04559c90fd52277cb9d1ae` | 20260217_mini-v2.0.0_gpt-5-mini/per_instance_details.json |
| `599f40af8d63b5971e73ab8afe1362a4dc8e3a6765b31e46c518d836e3ac1c16` | 20260217_mini-v2.0.0_gpt-5-mini/metadata.yaml |
| `3794b2c4b853845d97cf89db10f4264a0b27ba75f6b1bbbf1e34ddf6fa8a5c1f` | 20260217_mini-v2.0.0_kimi-k2-5-high/per_instance_details.json |
| `205dab6b9d0851bc1080baf7af7e845ea95b4908997a29095c6b7bb2c2b70484` | 20260217_mini-v2.0.0_kimi-k2-5-high/metadata.yaml |
| `62a26211006b557f1a31371ee6cf3119be5bdaed43dcce3fe6efedc0912c012c` | 20260217_mini-v2.0.0_minimax-2-5-high/per_instance_details.json |
| `9d11723206b90a1a3dc02b0a3c2c3870e8c487b756c36aff13120ad397e7abbc` | 20260217_mini-v2.0.0_minimax-2-5-high/metadata.yaml |
| `b597f9c833c8a90af39e7e9bd4c68675b1cd863d815670d2a69bbd4136194cd5` | 20260226_mini-v2.0.0_gemini-3-pro-high/per_instance_details.json |
| `ea89e3be751dad7ecfeb1c535118dd87f2560826455dc3304c384bfd98ec10eb` | 20260226_mini-v2.0.0_gemini-3-pro-high/metadata.yaml |
| `2217bde53ceffe19cfdb937fabe9c30018b631c973d6af42bcc77049d4ef12ed` | 20260901_mini-v2.4.2_gemini-3-5-flash/per_instance_details.json |
| `f952e0e14fc11be7467a9cbebb70040a92d4e1e66bd6fdb909cf575d894e064d` | 20260901_mini-v2.4.2_gemini-3-5-flash/metadata.yaml |

## Go image for the custom Go tasks (approved and pulled 2026-10-26)

- **Image:** `golang:1.27-bookworm@sha256:972b4110ba0f47539a975c31e52c64765e1ff19f2d74469ae4a595c6676e80a5` (official Docker Hub image; tag last updated 2026-10-21), pulled into the VM **by digest**. It reports `go1.27.3 linux/amd64`, 1.24 GB unpacked.
- **Used by:** the 12 tasks in [custom-tasks/go/](custom-tasks/go/). Each Dockerfile starts `FROM` this exact digest and only copies starter code; the tasks run with `allow_internet = false`.

### tmux in the custom Go run images (approved 2026-10-28)

Harbor's Terminus-2 agent drives the task container through tmux, which the task images lack, and the containers run without network. [vm/build-run-images.sh](vm/build-run-images.sh) builds `custom-go/<task>:run` `FROM custom-go/<task>:validate` with one apt layer:
- **Packages:** `tmux=3.3a-3`, `libevent-core-2.1-7=2.1.12-stable-8`, `libutempter0=1.2.1-3`, from Debian bookworm `main` (`deb.debian.org`, as configured in the base image). apt verified them against the signed Release file and the image's Debian archive keyring; versions are pinned, so a mismatch fails the build. `tmux -V` reports `tmux 3.3a` in every image.
- **Built 2026-10-28.** Image IDs:

| Task | `custom-go/<task>:run` image ID |
|---|---|
| agenda-bugfix | `sha256:3c6969a37f61f887cfea38a90cc3d5936665e141b05013903e620861680233f7` |
| conf-includes | `sha256:3bd3c61977e7f0e6a65e8a5ecb3f8d69f55eb561162f488766e0fc294dbf3316` |
| dagrun | `sha256:e25b682c7b445ed06af03a7b05c190fcdc52da0f1d455bac358b3fc692795c2e` |
| heatcache | `sha256:6f300a683a7e064fe9924142f960d637c03242f426c898821e56f3929591ea07` |
| logkv-store | `sha256:3a8f28d37e5b693e82242328e08c23f81c1b4578c8a2040b57d5d400e2af3025` |
| logtally-cli | `sha256:53d5a3ba010cdc06ad1fcc09ca0ac2ba97cc8590af35f483c698af51088ac6c0` |
| ordered-pool | `sha256:5d0ffcee61e9fcab8a2b6742ba091d288e59d1364c4cdf4d46f20e1370d931d2` |
| rowql | `sha256:b6f1e836c89d99a7a1ce7b7cef50c8d03320eb25bacfc2aa6e466c1dd520c9c4` |
| stencil-bugfix | `sha256:a3ebfb29005140a4554274cb77c0b18cdba130dd2d3f778a0d7f5b19076a2c39` |
| tagrle-codec | `sha256:b898c08f1991f66dc9d37193262b6541194e4a3b6191d9f886d28b310e8623cc` |
| throttle-bugfix | `sha256:e0f9813b91bb2af11fa9dcd6dfa0dabe5bbeec5347127b484d01babe62cc022b` |
| tinyvm-interp | `sha256:c4cb3755fe5ebfe5df516360c834dfb0e9f4cf59dcd54c4e6f75eb6e64c7d511` |

Model runs use run copies of the tasks ([vm/prep-custom-run.sh](vm/prep-custom-run.sh)): `docker_image` set to the `:run` image, `allow_internet` removed (it would start Harbor's egress sidecar, whose `gogost/gost` image is not approved), and networking removed by a task-level compose override (`network_mode: none`).

## Tonight: short tests only

The user asked for short tests tonight and the full runs tomorrow. Tonight's plan:

1. **Plumbing run with Gemma E4B:**
   - **2 SWE tasks:** #12 sympy__sympy-12096 and #14 psf__requests-6028, so only those 2 images are pulled tonight;
   - **2 Terminal-Bench tasks:** `regex-log` and `openssl-selfsigned-cert`, short and simple.
   - Checks: the harness configs, the key, no network in SWE containers, the git-history cleanup, scoring, `reasoning_effort` reaching the server, and results copied back to the host.
2. If that's clean: **the same 4 tasks with Qwen3.8 IQ4_XS**, as a first real data point and a timing check for tomorrow's estimates.

Tomorrow: pull the other 18 images by digest, then start the full runs.
