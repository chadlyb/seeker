python -W ignore /rv/s8621.py
python -m mypy --version 2>&1 | head -1
python -m mypy sphinx/builders/html/transforms.py 2>&1 | tail -4
mkdir -p /tmp/k && cd /tmp/k && echo "extensions=[]" > conf.py && cat > index.rst <<'R'
t
=
:kbd:`-` :kbd:`Shift-+` :kbd:`Ctrl- x` :kbd:`Ctrl + +`
R
python -m sphinx -q -b html . out 2>&1 | grep -v 'node class' | tail -3
grep -o '<kbd.*</kbd>' out/index.html | head -3
