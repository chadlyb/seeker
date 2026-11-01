#!/bin/bash
# usage: run.sh <instance_id> <base|model|gold> <script relative to /rv> [out]
id=$1; v=$2; s=$3
img=swebench/sweb.eval.x86_64.${id/__/_1776_}:latest
docker run --rm -e WITH_TEST="$WITH_TEST" --network none -v /tmp/rvC-work:/rv:ro --name "rvC-${id##*-}-$v-$$" -e V="$v" -e ID="$id" -i "$img" bash -c '
source /opt/miniconda3/bin/activate testbed >/dev/null 2>&1; cd /testbed
if [ "$V" != base ]; then git apply /rv/$ID/$V.patch || exit 99; fi
if [ -n "$WITH_TEST" ]; then git apply /rv/$ID/test.patch; fi
bash /rv/'"$s" 2>&1
