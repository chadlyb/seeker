#!/usr/bin/env bash
# Loads each model on the Mac in turn and runs m5probe against it through the tunnel.
# Run from Git Bash on the PC: bash run-all.sh | tee results-YYYYMMDD.txt
set -uo pipefail
cd "$(dirname "$0")"

ssh -N -o ExitOnForwardFailure=yes mac &
tunnel=$!
trap 'kill $tunnel 2>/dev/null' EXIT
sleep 3

remote() { ssh -n -o ClearAllForwardings=yes "${DS_HOST:-mac}" "$@"; }

# model | context length to load | -ctx sizes | features
while IFS='|' read -r m ctx sizes features; do
    echo "################ $m (context $ctx)"
    remote "lms unload --all >/dev/null 2>&1"
    start=$(date +%s)
    remote "lms load '$m' -c $ctx --parallel 1 -y 2>&1 | grep -iE 'error|loaded|GiB' | tail -2"
    echo "load: $(( $(date +%s) - start ))s"
    remote "lms ps 2>&1 | sed -n '3,6p'"
    ./m5probe.exe -model "$m" -ctx "$sizes" -features "$features"
    remote "echo \"wired: \$(vm_stat | awk '/wired down/ {printf \"%.1f GiB\", \$4*16384/1073741824}')\""
done <<'EOF'
qwen3.8-27b-mlx|70000|1000,8000,32000,64000|tools,json,vision
laguna-s-2.1-oq4e|70000|1000,8000,32000,64000|tools,json
qwen2.5-coder-7b|16384|1000,8000|fim,json
qwen2.5-coder-1.5b|16384|1000,8000|fim
qwen3-embedding-4b|8192||embed
EOF

remote "lms unload --all >/dev/null 2>&1"
