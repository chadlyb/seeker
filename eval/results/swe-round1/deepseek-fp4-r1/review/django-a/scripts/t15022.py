import django
from django.conf import settings
settings.configure(
    INSTALLED_APPS=['django.contrib.contenttypes', 'django.contrib.auth', 'django.contrib.admin', 'django.contrib.messages', 'django.contrib.sessions'],
    DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}},
    DEBUG=True,
)
django.setup()
from django.contrib import admin
from django.db import connection, models
from django.test.utils import CaptureQueriesContext


class P(models.Model):
    name = models.CharField(max_length=50)

    class Meta:
        app_label = 'auth'


class C(models.Model):
    p = models.ForeignKey(P, models.CASCADE)
    name = models.CharField(max_length=50)
    age = models.IntegerField()

    class Meta:
        app_label = 'auth'


with connection.schema_editor() as s:
    s.create_model(P)
    s.create_model(C)
mary = P.objects.create(name='Mary')
C.objects.create(p=mary, name='Ann', age=5)
C.objects.create(p=mary, name='Bob', age=6)


class PA(admin.ModelAdmin):
    search_fields = ['name', 'c__name', 'c__age']


pa = PA(P, admin.site)


def s(term):
    try:
        with CaptureQueriesContext(connection) as q:
            qs, dup = pa.get_search_results(None, P.objects.all(), term)
            n = qs.distinct().count() if dup else qs.count()
        print(repr(term[:30]), 'len', len(term), '-> rows', n, 'dup', dup, 'JOINs', q[0]['sql'].count('JOIN'))
    except Exception as e:
        print(repr(term[:30]), 'len', len(term), 'EXC', type(e).__name__, str(e)[:90])


s('')
s('   ')
s('Ann')
s('Mary Ann')
s('Ann Bob')    # each term matches a different child
s('Ann 6')      # name from one child, age from the other
s('Ann 5')      # same child
s('"Mary" "Ann"')
s('Ann ' * 5)
s('Ann ' * 80)
s('Ann ' * 1200)
