#!/bin/sh
# Run mini-swe-agent on SWE-bench Verified tasks against the model served through the host.
#
#   run-swe.sh <model-alias> <run-name> <instance-id regex> [max_output_tokens] [temperature] [step_limit]
#
# step_limit defaults to 100 (round 1's protocol); the leaderboard's runs use 250.
# SWE_STARTUP_EXTRA, if set, runs inside each task container before the git-history cleanup.
#
# Writes predictions and trajectories to ~/eval/runs/swe/<run-name>/. The API key is passed as
# OPENAI_API_KEY in the environment only (never written into configs or trajectories).
set -eu
MODEL=$1; RUN=$2; FILTER=$3; MAXOUT=${4:-16384}; TEMP=${5:-0.6}; STEPS=${6:-100}
DATA=$HOME/eval/data/swe-bench-verified-c104f840cc67f8b6eec6f759ebc8b2693d585d4a/hf
OUT=$HOME/eval/runs/swe/$RUN
EXTRA=${SWE_STARTUP_EXTRA:-}
mkdir -p "$OUT"

# LiteLLM model registry: context size and zero cost for the local model
cat > "$OUT/registry.json" <<EOF
{"openai/$MODEL": {"max_tokens": $MAXOUT, "max_output_tokens": $MAXOUT, "input_cost_per_token": 0.0,
  "output_cost_per_token": 0.0, "litellm_provider": "openai", "mode": "chat"},
 "$MODEL": {"max_tokens": $MAXOUT, "max_output_tokens": $MAXOUT, "input_cost_per_token": 0.0,
  "output_cost_per_token": 0.0, "litellm_provider": "openai", "mode": "chat"}}
EOF

# Overrides on top of mini-swe-agent's stock swebench.yaml
cat > "$OUT/override.yaml" <<EOF
agent:
  step_limit: $STEPS
  cost_limit: 0
environment:
  # no network inside task containers; never pull (images are pre-pulled by approved digest)
  run_args: ["--rm", "--network", "none", "--pull", "never"]
  container_timeout: "4h"
run:
  # remove git refs that could expose the upstream fix (tags, reflog, dangling objects)
  env_startup_command: "$EXTRA cd /testbed && (git tag -l | xargs -r git tag -d >/dev/null); git reflog expire --expire=now --all; git gc --prune=now --quiet; true"
model:
  model_name: "openai/$MODEL"
  cost_tracking: "ignore_errors"
  litellm_model_registry: "$OUT/registry.json"
  model_kwargs:
    api_base: "http://192.168.0.169:8080/v1"
    temperature: $TEMP
    max_tokens: $MAXOUT
    # A 32K-token reply can take ~13 min; the VM->host idle timeout is 3600 s since 2026-10-26 (see RESULTS-CODING.md)
    timeout: 1800
    drop_params: true
EOF

OPENAI_API_KEY=$(cat "$HOME/.config/llama/api-key") \
MSWEA_COST_TRACKING=ignore_errors \
  "$HOME/.local/bin/mini-extra" swebench \
    --subset "$DATA" --split test --filter "$FILTER" \
    -c swebench.yaml -c "$OUT/override.yaml" \
    -o "$OUT" -w 1 2>&1 | tee "$OUT/console.log"
