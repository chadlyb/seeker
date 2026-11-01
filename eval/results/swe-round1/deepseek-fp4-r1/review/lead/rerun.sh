#!/bin/sh
# Runs on the VM: ssh linuxvm-agent 'sh -s' < rerun.sh
# The lead reviewer's own reproductions of the main claimed regressions, base against patch.
# Uses throwaway containers without network.
R=$HOME/eval/runs/swe/deepseek-fp4-r1
W=$(mktemp -d /tmp/own-rerun.XXXX)
python3 -I - "$R/preds.json" "$W" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
for k, v in p.items():
    open(f"{sys.argv[2]}/{k}.diff", "w").write(v["model_patch"])
EOF

cat > "$W/13112.sh" <<'E'
source /opt/miniconda3/bin/activate testbed
cd /testbed; [ "$1" = patch ] && git apply /d/django__django-13112.diff
P=$(mktemp -d); cd $P; mkdir -p DJ_RegLogin/migrations
touch DJ_RegLogin/__init__.py DJ_RegLogin/migrations/__init__.py
cat > DJ_RegLogin/models.py <<'M'
from django.contrib.auth.models import AbstractUser
class MyUser(AbstractUser):
    pass
M
cat > settings.py <<'M'
SECRET_KEY='x'
INSTALLED_APPS=['django.contrib.auth','django.contrib.contenttypes','DJ_RegLogin']
DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':'db.sqlite3'}}
AUTH_USER_MODEL='DJ_RegLogin.MyUser'
M
export PYTHONPATH=$P:/testbed DJANGO_SETTINGS_MODULE=settings
python -m django check 2>&1 | tail -1
python -c "
import django; django.setup()
from django.apps import apps
print('get_app_config:', apps.get_app_config('DJ_RegLogin').label)" 2>&1 | tail -1
E

cat > "$W/13512.py" <<'E'
import django
from django.conf import settings
settings.configure(INSTALLED_APPS=[], USE_I18N=False)
django.setup()
from django.db import models
from django.contrib.admin.utils import display_for_field
from django import forms
v = {"a": "你好"}
print("admin readonly:", display_for_field(v, models.JSONField(), "-"))
print("form field:", forms.JSONField().prepare_value(v))
E

cat > "$W/25311.py" <<'E'
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent, PickEvent
fig, ax = plt.subplots()
ax.plot([1, 2], label="a")
leg = ax.legend()
d = leg.set_draggable(True)
fig.canvas.draw()
bb = leg.get_window_extent()
x, y = bb.x0 + bb.width / 2, bb.y0 + bb.height / 2
press = MouseEvent("button_press_event", fig.canvas, x, y, button=1)
fig.canvas.callbacks.process("pick_event", PickEvent("pick_event", fig.canvas, press, leg))
before = leg.get_window_extent().x0
d.disconnect()
fig.canvas.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", fig.canvas, x + 50, y, button=1))
fig.canvas.draw()
print("moved after disconnect (px):", round(leg.get_window_extent().x0 - before, 1))
E

cat > "$W/8621.sh" <<'E'
source /opt/miniconda3/bin/activate testbed
cd /testbed; [ "$1" = patch ] && git apply /d/sphinx-doc__sphinx-8621.diff
P=$(mktemp -d); cd $P; echo "extensions=[]" > conf.py
cat > index.rst <<'M'
A :kbd:`-` B :kbd:`Shift-+` C :kbd:`Ctrl- x` D :kbd:`x--y`
M
python -m sphinx -q -b html . out 2>&1 | grep -v Warning | head -3
grep -oE '<kbd class="kbd[^"]*">.*</kbd>' out/index.html | sed 's/ class="[^"]*"//g'
E

run() { docker run --rm --network none -i -v "$W:/d:ro" "swebench/sweb.eval.x86_64.$1:latest" bash -s; }
both() { # both <image> <diff> <command after apply>
    for m in base patch; do
        echo "--- $m"
        { echo "source /opt/miniconda3/bin/activate testbed; cd /testbed"
          [ "$m" = patch ] && echo "git apply /d/$2.diff"
          echo "$3"; } | run "$1" 2>&1
    done
}

echo "===== django-15161: queryset_pickle"
both django_1776_django-15161 django__django-15161 'cd tests; python runtests.py queryset_pickle 2>&1 | grep -E "^(ERROR|FAIL):|^Ran|^FAILED|^OK" | sort -u'

echo "===== django-13112: mixed-case app in a project"
for m in base patch; do
    echo "--- $m"; echo "bash /d/13112.sh $m" | run django_1776_django-13112 2>&1
done

echo "===== django-13512: JSON display"
both django_1776_django-13512 django__django-13512 'python /d/13512.py'

echo "===== matplotlib-25311: disconnect during a drag"
both matplotlib_1776_matplotlib-25311 matplotlib__matplotlib-25311 'python /d/25311.py 2>&1 | tail -3'

echo "===== sphinx-8621: kbd role"
for m in base patch; do
    echo "--- $m"; echo "bash /d/8621.sh $m" | run sphinx-doc_1776_sphinx-8621 2>&1
done

rm -rf "$W"
