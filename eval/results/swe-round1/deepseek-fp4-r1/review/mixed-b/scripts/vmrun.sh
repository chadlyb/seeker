#!/bin/bash
# Usage (inside the VM): vmrun.sh <instance_id> <base|patch|gold> [--tests] <command...>
# Starts a throwaway container with /tmp/rvB-work mounted read-only at /rv,
# applies the chosen patch (and the hidden test patch with --tests), then runs the command.
id=$1; mode=$2; shift 2
tp=0; if [ "$1" = "--tests" ]; then tp=1; shift; fi
img=swebench/sweb.eval.x86_64.${id/__/_1776_}:latest
docker run --rm --network none -i -v /tmp/rvB-work:/rv:ro -e ID="$id" -e MODE="$mode" -e TP=$tp -e CMD="$*" "$img" bash -c '
source /opt/miniconda3/bin/activate testbed >/dev/null
cd /testbed
case $MODE in
 patch) git apply --verbose /rv/patches/$ID.patch 2>&1 | tail -1;;
 gold) git apply --verbose /rv/gold/$ID.patch 2>&1 | tail -1;;
esac
[ $TP = 1 ] && git apply /rv/gold/$ID.test.patch
eval "$CMD"
'
