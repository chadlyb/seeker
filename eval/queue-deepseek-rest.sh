#!/bin/sh
# Waits for the pilot, then runs the remaining SWE-20 tasks, shortest first by Qwen 8-bit's time.
R=deepseek-1017-r1
P=$HOME/eval/runs/swe/$R.progress
until grep -q ALLDONE "$P"; do sleep 60; done
"$HOME/eval/bin/run-deepseek-seq.sh" "$R" \
  django__django-15741 django__django-13512 django__django-11740 django__django-11299 \
  django__django-11999 astropy__astropy-13453 pytest-dev__pytest-10081 django__django-14787 \
  sympy__sympy-12096 psf__requests-6028 sphinx-doc__sphinx-9602 django__django-15022 \
  django__django-13112 matplotlib__matplotlib-25311
echo "$(date '+%F %T') QUEUEDONE" >> "$P"
