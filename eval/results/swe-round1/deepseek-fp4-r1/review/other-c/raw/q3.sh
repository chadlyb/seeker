cd /tmp/rvC-work; sed -i 's/\r$//' *.sh; chmod -R a+rX .; rm -f q3.txt
for v in base model gold; do
 echo "pytest-dev__pytest-10081 $v pt10081b.sh" >> q3.txt
 echo "sphinx-doc__sphinx-8621 $v s8621b.sh" >> q3.txt
 echo "sphinx-doc__sphinx-9602 $v s9602b.sh" >> q3.txt
 echo "pydata__xarray-6461 $v xb.sh" >> q3.txt
done
xargs -P2 -L1 bash -c 'timeout 200 bash run.sh "$0" "$1" "$2" > out/brkb-$0-$1.txt 2>&1' < q3.txt
cd out; for f in brkb-*; do echo "===== $f"; cut -c1-230 $f; done
