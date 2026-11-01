cd /tmp/rvC-work
sed -i 's/--tb=no/--tb=no --continue-on-collection-errors/' wide-inner.sh
rm -f q2.txt out/wide2.done
for t in pydata__xarray-6461 pytest-dev__pytest-7490 pytest-dev__pytest-10081; do for v in base model gold; do echo "W $t $v" >> q2.txt; done; done
for v in base model gold; do
 echo "B matplotlib__matplotlib-25311 $v m.sh" >> q2.txt
 echo "B pydata__xarray-6461 $v x.sh" >> q2.txt
 echo "B pytest-dev__pytest-10081 $v pt10081.sh" >> q2.txt
 echo "B pytest-dev__pytest-7490 $v pt7490.sh" >> q2.txt
 echo "B sphinx-doc__sphinx-8621 $v s8621.sh" >> q2.txt
 echo "B sphinx-doc__sphinx-9602 $v s9602.sh" >> q2.txt
 echo "B sympy__sympy-12096 $v sym.sh" >> q2.txt
done
xargs -P2 -L1 bash -c 'if [ "$0" = W ]; then WITH_TEST=1 timeout 1200 bash run.sh "$1" "$2" wide-inner.sh > out/wide2-$1-$2.txt 2>&1; else timeout 400 bash run.sh "$1" "$2" "$3" > out/brk-$1-$2.txt 2>&1; fi' < q2.txt
echo done > out/wide2.done
