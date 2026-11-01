#!/bin/bash
# End-to-end scenarios for a mixed-case app in a real project. Runs in the container.
# Usage: p13112.sh
source /opt/miniconda3/bin/activate testbed
export PYTHONPATH=/testbed PYTHONUNBUFFERED=1
W=/tmp/proj; rm -rf $W; mkdir -p $W/DJ_RegLogin/migrations; cd $W
cat > settings.py <<'PY'
import os
SECRET_KEY = 'x'
INSTALLED_APPS = [os.environ.get('APPCFG', 'DJ_RegLogin'), 'django.contrib.contenttypes', 'django.contrib.auth']
DATABASES = {'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': '/tmp/proj/db.sqlite3'}}
DEFAULT_AUTO_FIELD = 'django.db.models.AutoField'
PY
touch DJ_RegLogin/__init__.py DJ_RegLogin/migrations/__init__.py
cat > DJ_RegLogin/apps.py <<'PY'
from django.apps import AppConfig
class DJ_RegLoginConfig(AppConfig):
    name = 'DJ_RegLogin'
    verbose_name = 'Contents'
class ExplicitLabel(AppConfig):
    name = 'DJ_RegLogin'
    label = 'DJ_RegLogin'
PY
models_issue() { cat > DJ_RegLogin/models.py <<'PY'
from django.db import models
class Category(models.Model):
    title = models.CharField(max_length=100)
class Content(models.Model):
    title = models.CharField(max_length=100)
    category = models.ForeignKey(Category, on_delete=models.CASCADE)
    cats = models.ManyToManyField(Category, related_name='m')
PY
}
reset() { rm -f db.sqlite3 DJ_RegLogin/migrations/0*.py; rm -rf DJ_RegLogin/migrations/__pycache__; }
dj() { DJANGO_SETTINGS_MODULE=settings python -m django "$@" 2>&1 | tail -${TAILN:-6}; }
pyq() { DJANGO_SETTINGS_MODULE=settings python -c "$1" 2>&1 | tail -3; }

echo "=== S1 issue: default config, makemigrations (no label arg) + migrate"
models_issue; reset
dj makemigrations; dj migrate
pyq "
import django;django.setup()
from django.apps import apps
from DJ_RegLogin.models import Content
print('label=',Content._meta.app_label,'table=',Content._meta.db_table,'labels=',[a.label for a in apps.get_app_configs()][:1])
"
echo "--- generated migration refs:"; grep -n "to=\|dependencies\|'DJ\|'dj" DJ_RegLogin/migrations/0001_initial.py | head

echo "=== S2 makemigrations DJ_RegLogin (by the name the user knows)"
reset; dj makemigrations DJ_RegLogin

echo "=== S3 explicit AppConfig.label = 'DJ_RegLogin'"
reset; APPCFG=DJ_RegLogin.apps.ExplicitLabel dj makemigrations
APPCFG=DJ_RegLogin.apps.ExplicitLabel dj migrate

echo "=== S4 string reference ForeignKey('DJ_RegLogin.Category')"
cat > DJ_RegLogin/models.py <<'PY'
from django.db import models
class Category(models.Model):
    title = models.CharField(max_length=100)
class Content(models.Model):
    category = models.ForeignKey('DJ_RegLogin.Category', on_delete=models.CASCADE)
PY
reset; dj makemigrations; dj check

echo "=== S5 upgrade path: project already migrated with label DJ_RegLogin (hand-written existing migrations and DB)"
models_issue; reset
cat > DJ_RegLogin/migrations/0001_initial.py <<'PY'
from django.db import migrations, models
class Migration(migrations.Migration):
    initial = True
    dependencies = []
    operations = [migrations.CreateModel('Category', [('id', models.AutoField(primary_key=True)), ('title', models.CharField(max_length=100))])]
PY
cat > DJ_RegLogin/migrations/0002_second.py <<'PY'
from django.db import migrations, models
class Migration(migrations.Migration):
    dependencies = [('DJ_RegLogin', '0001_initial')]
    operations = [migrations.AddField('Category', 'x', models.IntegerField(default=0))]
PY
dj showmigrations DJ_RegLogin
dj migrate
echo "=== S5b get_app_config with original label"
pyq "
import django;django.setup()
from django.apps import apps
print(apps.get_app_config('DJ_RegLogin'))
"
echo "=== S6 Meta.app_label mixed case on a model in the app"
cat > DJ_RegLogin/models.py <<'PY'
from django.db import models
class Category(models.Model):
    class Meta:
        app_label = 'DJ_RegLogin'
class Content(models.Model):
    category = models.ForeignKey(Category, on_delete=models.CASCADE)
    class Meta:
        app_label = 'DJ_RegLogin'
PY
reset; rm -f DJ_RegLogin/migrations/0*.py; dj makemigrations; dj check
echo "=== S7 AUTH_USER_MODEL style reference to mixed-case app"
cat > DJ_RegLogin/models.py <<'PY'
from django.contrib.auth.models import AbstractUser
class MyUser(AbstractUser):
    pass
PY
cat >> settings.py <<'PY'
AUTH_USER_MODEL = 'DJ_RegLogin.MyUser'
PY
reset; dj check; dj makemigrations
