grep -rln "pandas.core.computation.ops import UndefinedVariableError" xarray | head
grep -rl "pandas.core.computation.ops import UndefinedVariableError" xarray | xargs -r sed -i 's/from pandas.core.computation.ops import UndefinedVariableError/from pandas.errors import UndefinedVariableError/'
timeout 900 python -m pytest -q -p no:cacheprovider --tb=no -rfE --continue-on-collection-errors xarray/tests/test_options.py xarray/tests/test_merge.py xarray/tests/test_dataarray.py xarray/tests/test_dataset.py 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | sed 's/ - .*//'
