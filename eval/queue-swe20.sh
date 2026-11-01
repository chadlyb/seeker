#!/bin/sh
# Runs all 20 SWE tasks one at a time, shortest first by deepseek-1017-r1's time, then scores them.
# It removes later package copies from each task container first. See OVERNIGHT-HANDOFF.md.
#
#   nohup ~/eval/bin/queue-swe20.sh <run> > ~/eval/runs/swe/<run>.queue.log 2>&1 &
RUN=$1
D=$HOME/eval/runs/swe/$RUN
P=$D.progress
mkdir -p "$D"

# The package cache holds later releases, such as xarray 2025.4 in xarray-6461. The requests task also
# loses every copy outside /testbed, since base and pip's bundled copies all hold the upstream fix.
SWE_STARTUP_EXTRA='rm -rf /opt/miniconda3/pkgs; if [ -d /testbed/requests ]; then rm -rf /opt/miniconda3/lib/python3*/site-packages/requests /opt/miniconda3/lib/python3*/site-packages/pip/_vendor/requests /opt/miniconda3/envs/testbed/lib/python3*/site-packages/pip/_vendor/requests /usr/lib/python3/dist-packages/pip/_vendor/requests; fi;'
export SWE_STARTUP_EXTRA

for id in \
    django__django-15851 django__django-15741 django__django-14787 django__django-17029 \
    django__django-11999 django__django-11299 django__django-13512 django__django-11740 \
    pytest-dev__pytest-10081 astropy__astropy-13453 psf__requests-6028 pydata__xarray-6461 \
    django__django-15161 sphinx-doc__sphinx-8621 matplotlib__matplotlib-25311 django__django-15022 \
    sympy__sympy-12096 sphinx-doc__sphinx-9602 pytest-dev__pytest-7490 django__django-13112; do
    echo "$(date '+%F %T') start $id" >> "$P"
    "$HOME/eval/bin/run-swe.sh" deepseek-flash-mac "$RUN" "^$id\$" 16384 1.0
    echo "$(date '+%F %T') end $id rc=$?" >> "$P"
    cp "$D/console.log" "$D/console-$id.log" 2>/dev/null
done
echo "$(date '+%F %T') ALLDONE" >> "$P"
"$HOME/eval/bin/score-swe.sh" "$RUN" 2 > "$D.score.log" 2>&1
echo "$(date '+%F %T') SCORED rc=$?" >> "$P"
