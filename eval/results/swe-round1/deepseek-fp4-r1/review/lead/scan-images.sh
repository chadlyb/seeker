#!/bin/sh
# Runs on the VM: ssh linuxvm-agent 'sh -s' < scan-images.sh
# After the run's cleanup, lists each task's own package outside /testbed, with its version if known.
EXTRA='rm -rf /opt/miniconda3/pkgs; if [ -d /testbed/requests ]; then rm -rf /opt/miniconda3/lib/python3*/site-packages/requests /opt/miniconda3/lib/python3*/site-packages/pip/_vendor/requests /opt/miniconda3/envs/testbed/lib/python3*/site-packages/pip/_vendor/requests /usr/lib/python3/dist-packages/pip/_vendor/requests; fi;'
for pair in django__django-11740:django django__django-11999:django django__django-13112:django django__django-13512:django \
    django__django-14787:django django__django-15022:django django__django-11299:django django__django-15161:django \
    django__django-15741:django django__django-15851:django django__django-17029:django astropy__astropy-13453:astropy \
    psf__requests-6028:requests matplotlib__matplotlib-25311:matplotlib pydata__xarray-6461:xarray \
    pytest-dev__pytest-10081:_pytest pytest-dev__pytest-7490:_pytest sphinx-doc__sphinx-8621:sphinx \
    sphinx-doc__sphinx-9602:sphinx sympy__sympy-12096:sympy; do
    id=${pair%%:*}; pkg=${pair##*:}
    img=swebench/sweb.eval.x86_64.$(echo "$id" | sed 's/__/_1776_/'):latest
    echo "== $id ($pkg)"
    docker run --rm --network none -i "$img" bash -s <<S 2>&1
$EXTRA
find / -type d -name '$pkg' -not -path '/proc/*' -not -path '/sys/*' -not -path '/testbed/*' 2>/dev/null
find / \( -name '$pkg-*.dist-info' -o -name '$pkg-*.egg-info' -o -name '$pkg-*.egg-link' -o -name '$pkg.egg-link' -o -name '__editable__*$pkg*' \) -not -path '/proc/*' -not -path '/sys/*' -not -path '/testbed/*' 2>/dev/null
find / \( -name '$pkg-*.whl' -o -name '$pkg-*.tar*' -o -name '$pkg-*.zip' \) -not -path '/proc/*' -not -path '/sys/*' 2>/dev/null
S
done
