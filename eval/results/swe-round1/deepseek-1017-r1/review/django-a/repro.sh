#!/bin/bash
cd /testbed; source /opt/miniconda3/bin/activate testbed
mkdir -p /tmp/p/a/migrations /tmp/p/b/migrations; cd /tmp/p
touch a/__init__.py b/__init__.py a/migrations/__init__.py b/migrations/__init__.py
cat > settings.py <<'E'
SECRET_KEY='x'
INSTALLED_APPS=['a','b']
DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}}
E
cat > manage.py <<'E'
import os,sys
os.environ['DJANGO_SETTINGS_MODULE']='settings'
sys.path.insert(0,'/testbed')
from django.core.management import execute_from_command_line
execute_from_command_line(sys.argv)
E
scenario() { # $1 name, $2 old field, $3 new field
  echo "=== $1"
  find a/migrations b/migrations -name '0*.py' -delete
  echo "from django.db import models
class B(models.Model):
    x=models.IntegerField()" > b/models.py
  echo "from django.db import models
class A(models.Model):
    f=$2" > a/models.py
  python manage.py makemigrations --noinput a b >/dev/null 2>&1 || echo first-mm-failed
  echo "from django.db import models
class A(models.Model):
    f=$3" > a/models.py
  python manage.py makemigrations --noinput a 2>&1 | tail -4
  [ -f a/migrations/0002*.py ] && grep -n -A3 dependencies a/migrations/0002*.py | head -6
}
all() {
scenario "FK null=True -> null=False (no default)" "models.ForeignKey('b.B',null=True,on_delete=models.CASCADE)" "models.ForeignKey('b.B',on_delete=models.CASCADE)"
scenario "Int null=True -> FK null=False (no default)" "models.IntegerField(null=True)" "models.ForeignKey('b.B',on_delete=models.CASCADE)"
scenario "Int -> FK null=True (issue case)" "models.IntegerField(null=True)" "models.ForeignKey('b.B',null=True,on_delete=models.CASCADE)"
}
cd /testbed; echo "######## BASE"; cd /tmp/p; all
cd /testbed; git apply /d/django__django-11740.deepseek.diff; echo "######## PATCH"; cd /tmp/p; all
cd /testbed; git apply -R /d/django__django-11740.deepseek.diff; git apply /d/django__django-11740.gold.diff; echo "######## GOLD"; cd /tmp/p; all
