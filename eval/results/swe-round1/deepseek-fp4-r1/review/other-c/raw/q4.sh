cd /tmp/rvC-work
python3 - <<'P'
s=open('s9602b.sh').read()
s=s.replace("class E: pass\n","class Env:\n    class config: python_use_unqualified_type_names=False\n    ref_context={}\n")
s=s.replace("_parse_annotation(a, None)","_parse_annotation(a, Env)")
open('s9602b.sh','w').write(s)
P
cat > xw.sh <<'E'
grep -rln "pandas.core.computation.ops import UndefinedVariableError" xarray | head
grep -rl "pandas.core.computation.ops import UndefinedVariableError" xarray | xargs -r sed -i 's/from pandas.core.computation.ops import UndefinedVariableError/from pandas.errors import UndefinedVariableError/'
timeout 900 python -m pytest -q -p no:cacheprovider --tb=no -rfE --continue-on-collection-errors xarray/tests/test_options.py xarray/tests/test_merge.py xarray/tests/test_dataarray.py xarray/tests/test_dataset.py 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | sed 's/ - .*//'
E
sed -i 's/\r$//' *.sh; chmod -R a+rX .
for v in base model; do timeout 200 bash run.sh sphinx-doc__sphinx-9602 $v s9602b.sh > out/brkb-sphinx-doc__sphinx-9602-$v.txt 2>&1 & done; wait
timeout 200 bash run.sh sphinx-doc__sphinx-9602 gold s9602b.sh > out/brkb-sphinx-doc__sphinx-9602-gold.txt 2>&1
cut -c1-190 out/brkb-sphinx-doc__sphinx-9602-base.txt | grep -v version_info | tail -n +6; echo; for v in model gold; do echo == $v; grep -vE 'version_info|isinstance|return|raise|^$|Removed|for n in' out/brkb-sphinx-doc__sphinx-9602-$v.txt | cut -c1-190; done
for v in base model; do timeout 950 bash run.sh pydata__xarray-6461 $v xw.sh > out/xw-$v.txt 2>&1 & done; wait
for v in base model gold; do :; done
timeout 950 bash run.sh pydata__xarray-6461 gold xw.sh > out/xw-gold.txt 2>&1
for v in base model gold; do echo "== xw $v"; grep -E 'passed|failed' out/xw-$v.txt | tail -n 1; done
diff <(grep -E '^(FAILED|ERROR)' out/xw-base.txt|sort) <(grep -E '^(FAILED|ERROR)' out/xw-model.txt|sort); diff <(grep -E '^(FAILED|ERROR)' out/xw-base.txt|sort) <(grep -E '^(FAILED|ERROR)' out/xw-gold.txt|sort); grep -E '^(FAILED|ERROR)' out/xw-base.txt | head -5
