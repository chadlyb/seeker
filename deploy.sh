#!/usr/bin/env bash
# Runs on the PC, from Git Bash. Copies this repo's code to the Mac, which has no working git.
# Each deployed folder gets a DEPLOYED file naming the commit it came from.
#
#   deploy.sh            copy the converter, server and test drivers, the reduced runtime, and dsnative's source
#   deploy.sh --check    compare what's on the Mac with this working tree; copies nothing
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd)
runtime_src="$repo/reference/src/DeepInfer-Mac-a4df33c552591f4562e9d584f4faff641697b58a"
nas=${DEPLOY_NAS:-/n/ai-models/DeepSeek-V4.1-Flash-1017}
ssh_opts=(-o ClearAllForwardings=yes)
tool_dir='~/dsconvert'
run_dir='~/deepinfer-smoke'
native_dir='~/dsnative'
# dsnative builds on the Mac, so only its sources go across
mapfile -t native_files < <(cd "$repo/native" && find Makefile src tests metal -type f | sort)

# Only what a text-only run needs. See AUDIT.md for why the rest of the runtime stays out.
runtime_files=(
    deepinfer_mac/__init__.py deepinfer_mac/engine.py deepinfer_mac/store.py deepinfer_mac/weights.py
    deepinfer_mac/format.py deepinfer_mac/model/engram.py deepinfer_mac/model/model.py
    deepinfer_mac/model/ops.py deepinfer_mac/model/vision.py deepinfer_mac/dspark.py
)
converter_files=(dsconvert.py test_dsconvert.py check_build.py)
smoke_files=(smoke.py long_prompt.py trace_routes.py simulate_cache.py profile_decode.py dspark_speed.py batch_vs_single.py score_official.py profile_compute.py hc_kernel.py speed_patches.py predictor_data.py fit_predictor.py horizon_check.py sinkhorn_parity.py engram_fp8.py bench_qmm.py time_sampling.py sampling_parity.py refeed_parity.py dump_reference.py export_engram_hash.py apply_fp4_runtime.py check_fp4_record.py run-smoke.sh)
# apply_fp4_runtime.py changes these on the Mac, so --check can't compare them with the reference.
patched_files=(deepinfer_mac/format.py deepinfer_mac/store.py deepinfer_mac/model/model.py)
mac_py=${DEPLOY_PY:-'~/vllm-metal/venv/bin/python'}
server_files=(dsserve.py test_dsserve.py run-server.sh native_llm.py test_native.py pyhost.c)
corpus_files=(
    inference/model.py encoding/encoding.py inference/kernel.py README.md inference/convert.py
    inference/generate.py inference/engram.py inference/image_processor.py inference/vision.py
    encoding/README.md inference/README.md LICENSE
)

commit() {
    local id
    id=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo none)
    if [ -n "$(git -C "$repo" status --porcelain -- converter smoke server native ':(exclude)*/logs/*' 2>/dev/null)" ]; then
        id="$id+uncommitted"
    fi
    echo "$id"
}

check() {
    local dir=$1 root=$2 bad=0 local_sum mac_sum f
    shift 2
    for f in "$@"; do
        local_sum=$(sha256sum "$root/$f" | cut -d' ' -f1)
        mac_sum=$(ssh -n "${ssh_opts[@]}" "${DS_HOST:-mac}" "shasum -a 256 $dir/$f 2>/dev/null" | cut -d' ' -f1)
        if [ "$local_sum" = "$mac_sum" ]; then
            echo "same    $dir/$f"
        else
            echo "DIFFERS $dir/$f"
            bad=1
        fi
    done
    return "$bad"
}

if [ "${1:-}" = --check ]; then
    rc=0
    check "$tool_dir" "$repo/converter" "${converter_files[@]}" || rc=1
    check "$run_dir" "$repo/smoke" "${smoke_files[@]}" || rc=1
    check "$run_dir" "$repo/server" "${server_files[@]}" || rc=1
    unpatched=()
    for f in "${runtime_files[@]}"; do
        case " ${patched_files[*]} " in
        *" $f "*) ;;
        *) unpatched+=("$f") ;;
        esac
    done
    check "$run_dir" "$runtime_src" "${unpatched[@]}" || rc=1
    check "$native_dir" "$repo/native" "${native_files[@]}" || rc=1
    ssh -n "${ssh_opts[@]}" "${DS_HOST:-mac}" "echo deployed from: \$(cat $run_dir/DEPLOYED 2>/dev/null)"
    exit "$rc"
fi

id=$(commit)
tar -C "$repo/converter" -cf - "${converter_files[@]}" |
    ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "mkdir -p $tool_dir && tar -C $tool_dir -xf - && echo $id > $tool_dir/DEPLOYED"
tar -C "$runtime_src" -cf - "${runtime_files[@]}" |
    ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "mkdir -p $run_dir && tar -C $run_dir -xf -"
tar -C "$repo/smoke" -cf - "${smoke_files[@]}" | ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "tar -C $run_dir -xf -"
tar -C "$repo/server" -cf - "${server_files[@]}" | ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "tar -C $run_dir -xf -"
ssh -n "${ssh_opts[@]}" "${DS_HOST:-mac}" "$mac_py -I -B $run_dir/apply_fp4_runtime.py $run_dir $run_dir"
(cd "$nas" && cat "${corpus_files[@]}") | ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "cat > $run_dir/corpus.txt"
ssh -n "${ssh_opts[@]}" "${DS_HOST:-mac}" "chmod +x $run_dir/run-smoke.sh $run_dir/run-server.sh; rm -f $run_dir/run.sh; echo $id > $run_dir/DEPLOYED"
tar -C "$repo/native" -cf - "${native_files[@]}" |
    ssh "${ssh_opts[@]}" "${DS_HOST:-mac}" "mkdir -p $native_dir && tar -C $native_dir -xf - && echo $id > $native_dir/DEPLOYED"
echo "deployed $id"
