mkdir -p /tmp/k && cd /tmp/k && echo "extensions=[]" > conf.py && cat > index.rst <<'R'
t
=
:kbd:`Ctrl- x`

:kbd:`x--y`
R
python -m sphinx -q -b html . out 2>&1 | grep -v 'node class' | tail -3
grep -o '<kbd.*</kbd>' out/index.html | sed 's/ class="kbd docutils literal notranslate"//g'
