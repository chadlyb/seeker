#!/bin/bash
# Local helper: run one break script in a throwaway container.
# Usage: s.sh <django-NNNNN> <base|patch|gold> <script-under-scripts> ; prints to stdout.
cd "$(dirname "$0")/.."
ID=$1; M=$2; S=$3
IMG=swebench/sweb.eval.x86_64.django_1776_$ID:latest
case $S in
  *.py) INNER="bash /tmp/rv/scripts/driver.sh $ID $M 0 '' $S" ;;
  *.sh) INNER="source /opt/miniconda3/bin/activate testbed; cd /testbed; case $M in patch) git apply /tmp/rv/patches/django__$ID.diff;; gold) git apply /tmp/rv/gold/django__$ID.gold.diff;; esac; echo '### $ID $M'; bash /tmp/rv/scripts/$S" ;;
esac
tar -cf - patches gold scripts | ssh linuxvm-agent "docker run --rm --network none -i --name rvA-s-$ID-$M-$$ $IMG bash -c \"mkdir -p /tmp/rv && tar x -C /tmp/rv && $INNER\""
