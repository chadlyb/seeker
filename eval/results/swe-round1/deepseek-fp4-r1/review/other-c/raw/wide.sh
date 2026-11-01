#!/bin/bash
# wide-test queue: runs each id/variant with 2 at most at once
cd /tmp/rvC-work
mkdir -p out
cat > /tmp/rvC-work/jobs.txt <<J
matplotlib__matplotlib-25311 lib/matplotlib/tests/test_offsetbox.py lib/matplotlib/tests/test_legend.py lib/matplotlib/tests/test_pickle.py lib/matplotlib/tests/test_text.py lib/matplotlib/tests/test_backend_bases.py lib/matplotlib/tests/test_widgets.py
pydata__xarray-6461 xarray/tests/test_computation.py xarray/tests/test_options.py xarray/tests/test_merge.py xarray/tests/test_dataarray.py xarray/tests/test_dataset.py
pytest-dev__pytest-10081 testing/test_unittest.py testing/test_debugging.py testing/test_skipping.py testing/test_runner.py
pytest-dev__pytest-7490 testing/test_skipping.py testing/test_unittest.py testing/test_runner.py testing/test_mark.py testing/test_junitxml.py testing/test_terminal.py testing/test_stepwise.py
sphinx-doc__sphinx-8621 tests/test_markup.py tests/test_build_html.py tests/test_transforms_post_transforms_code.py
sphinx-doc__sphinx-9602 tests/test_domain_py.py tests/test_ext_autodoc.py tests/test_ext_autodoc_configs.py tests/test_ext_autodoc_autofunction.py tests/test_util_typing.py tests/test_util_inspect.py tests/test_build_latex.py tests/test_build_text.py
J
: > /tmp/rvC-work/q.txt
while read -r id tests; do
  printf '%s\n' "$tests" > /tmp/rvC-work/$id/tests.txt
  for v in base model gold; do echo "$id $v" >> /tmp/rvC-work/q.txt; done
done < /tmp/rvC-work/jobs.txt
for v in base model gold; do echo "sympy__sympy-12096 $v" >> /tmp/rvC-work/q.txt; done
xargs -P2 -L1 bash -c 'if [ "$0" = sympy__sympy-12096 ]; then s=sympywide.sh; else s=wide-inner.sh; fi; WITH_TEST=1 timeout 1500 bash /tmp/rvC-work/run.sh "$0" "$1" $s > /tmp/rvC-work/out/wide-$0-$1.txt 2>&1' < /tmp/rvC-work/q.txt
echo ALLDONE > /tmp/rvC-work/out/wide.done
