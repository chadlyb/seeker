# TODO

## Imminent

- Compare a few records byte for byte with the reference's record function (Plan Phase 2.3). The code path uses the same MLX calls, but only that comparison would confirm it.

## Known gaps

- Quality numbers measure weight error, not model behavior. Plan Phase 4 tests the model.
- Uses `~/vllm-metal/venv`. The plan asks for a project venv once the runtime work needs its own packages.

## Parked

- Hash-check the NAS shards if the model misbehaves. `N:\ai-models\notes.md` says their contents are unconfirmed, and the build inherits any corruption. Compare them with the sha256 values published by `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `1bae0e1088993b9b82de08f59de5be5a34e42170` (one metadata request, then about 70 minutes of NAS reads). Shard 43 already matches. Rebuild only the tasks of a shard that fails.
- A higher-precision build (4-bit experts throughout, about 280 GB). The 2-bit layers show the most weight error, so look here first if Phase 4 finds quality problems.
- Reading the NAS directly from the Mac, which would remove staging but needs NAS credentials on the Mac.
