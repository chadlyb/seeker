python -m pytest -q --no-header -p no:cacheprovider -rfE --tb=no --continue-on-collection-errors $(cat /rv/$ID/tests.txt) 2>&1 | tail -150
