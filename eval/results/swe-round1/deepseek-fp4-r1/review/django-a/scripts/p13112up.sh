#!/bin/bash
# Upgrade path. Start on unpatched code, migrate a mixed-case app, add a row. Then apply the fix (arg 1: patch or gold).
MODE=$1
source /opt/miniconda3/bin/activate testbed
export PYTHONPATH=/testbed DJANGO_SETTINGS_MODULE=settings PYTHONUNBUFFERED=1
cd /testbed; git status --short | head -3
W=/tmp/proj; mkdir -p $W/DJ_RegLogin/migrations; cd $W
cat > settings.py <<'PY'
SECRET_KEY = 'x'
INSTALLED_APPS = ['DJ_RegLogin', 'django.contrib.contenttypes']
DATABASES = {'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': '/tmp/proj/db.sqlite3'}}
PY
touch DJ_RegLogin/__init__.py DJ_RegLogin/migrations/__init__.py
cat > DJ_RegLogin/models.py <<'PY'
from django.db import models
class Category(models.Model):
    title = models.CharField(max_length=100)
PY
python -m django makemigrations 2>&1 | tail -2
python -m django migrate 2>&1 | tail -1
Q="
import django;django.setup()
from DJ_RegLogin.models import Category as C
print('table', C._meta.db_table)
print('rows', C.objects.count())
"
python -c "
import django;django.setup()
from DJ_RegLogin.models import Category as C
C.objects.create(title='keep me')
"
echo "--- before fix"; python -c "$Q" 2>&1 | tail -2
(cd /testbed; case $MODE in patch) git apply /tmp/rv/patches/django__django-13112.diff;; gold) git apply /tmp/rv/gold/django__django-13112.gold.diff;; esac)
echo "--- after applying $MODE, no other change"
python -c "$Q" 2>&1 | tail -2
python -m django showmigrations 2>&1 | grep -iA2 'dj_reglogin'
echo "--- migrate"; python -m django migrate 2>&1 | tail -3
python -c "$Q" 2>&1 | tail -2
python -c "
import sqlite3
print(sorted(r[0] for r in sqlite3.connect('/tmp/proj/db.sqlite3').execute(\"select name from sqlite_master where type='table' and lower(name) like 'dj_%'\")))
"
