#!/bin/bash
# End-to-end makemigrations + migrate with a real project. Runs in the container.
source /opt/miniconda3/bin/activate testbed
export PYTHONPATH=/testbed PYTHONUNBUFFERED=1
W=/tmp/proj; mkdir -p $W; cd $W
cat > settings.py <<'PY'
SECRET_KEY = 'x'
INSTALLED_APPS = ['alpha', 'zeta']
DATABASES = {'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': '/tmp/proj/db.sqlite3'}}
PY
fresh() { rm -rf alpha zeta db.sqlite3; mkdir -p alpha/migrations zeta/migrations; touch alpha/__init__.py zeta/__init__.py alpha/migrations/__init__.py zeta/migrations/__init__.py; }
dj() { DJANGO_SETTINGS_MODULE=settings python -m django "$@" > /tmp/out.txt 2>&1; rc=$?; tail -${TAILN:-4} /tmp/out.txt; [ $rc -eq 0 ] || echo "[exit $rc]"; }
hdr() { echo; echo "=== $1"; }
deps() { for f in alpha/migrations/0002*.py zeta/migrations/0002*.py; do [ -f "$f" ] && { echo "$f:"; sed -n '/dependencies = \[/,/\]/p' "$f"; }; done; }

hdr "S1 the issue: alpha.Book.author UUID -> FK(zeta.Author). Fresh DB: makemigrations v1, v2, then migrate."
fresh
cat > zeta/models.py <<'PY'
from django.db import models
class Author(models.Model):
    pass
PY
cat > alpha/models.py <<'PY'
from django.db import models
class Book(models.Model):
    author = models.UUIDField(null=True)
PY
dj makemigrations
cat > alpha/models.py <<'PY'
from django.db import models
class Book(models.Model):
    author = models.ForeignKey('zeta.Author', models.SET_NULL, null=True)
PY
dj makemigrations; deps
echo "--- migrate alpha only (no zeta yet)"; dj migrate alpha

hdr "S2 same target: FK(zeta.Author) -> FK(zeta.Author, to_field='slug'), with slug added in the same run."
fresh
cat > zeta/models.py <<'PY'
from django.db import models
class Author(models.Model):
    pass
PY
cat > alpha/models.py <<'PY'
from django.db import models
class Book(models.Model):
    author = models.ForeignKey('zeta.Author', models.SET_NULL, null=True)
PY
dj makemigrations; dj migrate
cat > zeta/models.py <<'PY'
from django.db import models
class Author(models.Model):
    slug = models.SlugField(unique=True, null=True)
PY
cat > alpha/models.py <<'PY'
from django.db import models
class Book(models.Model):
    author = models.ForeignKey('zeta.Author', models.SET_NULL, null=True, to_field='slug')
PY
dj makemigrations; deps
echo "--- migrate (both apps pending)"; TAILN=8 dj migrate
echo "--- sqlmigrate-free check of a fresh DB:"; rm -f db.sqlite3; TAILN=8 dj migrate

hdr "S3 same target: through model moves to a new model in the other app."
fresh
cat > zeta/models.py <<'PY'
from django.db import models
class Author(models.Model):
    pass
PY
cat > alpha/models.py <<'PY'
from django.db import models
class Book(models.Model):
    authors = models.ManyToManyField('zeta.Author', through='alpha.OldT')
class OldT(models.Model):
    b = models.ForeignKey(Book, models.CASCADE)
    a = models.ForeignKey('zeta.Author', models.CASCADE)
PY
dj makemigrations; dj migrate
cat > zeta/models.py <<'PY'
from django.db import models
class Author(models.Model):
    pass
class NewT(models.Model):
    b = models.ForeignKey('alpha.Book', models.CASCADE)
    a = models.ForeignKey(Author, models.CASCADE)
PY
cat > alpha/models.py <<'PY'
from django.db import models
class Book(models.Model):
    authors = models.ManyToManyField('zeta.Author', through='zeta.NewT')
class OldT(models.Model):
    b = models.ForeignKey(Book, models.CASCADE)
    a = models.ForeignKey('zeta.Author', models.CASCADE)
PY
dj makemigrations; deps
echo "--- migrate"; TAILN=8 dj migrate
