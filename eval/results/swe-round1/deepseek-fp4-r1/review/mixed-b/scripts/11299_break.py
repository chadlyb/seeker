# Add check constraints on SQLite with data present; print the SQL and test the table remake.
import django
from django.conf import settings
settings.configure(DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}}, INSTALLED_APPS=[])
django.setup()
from django.apps import apps
from django.db import models, connection, IntegrityError, transaction
from django.db.models import Q, F

CASES = {
    'issue': Q(flag__exact=True, a__isnull=False) | Q(flag__exact=False),
    'and_only_nested': Q(Q(a=1) & Q(b=2)),
    'deep': (Q(a=1) & (Q(b=2) | Q(Q(b=3) & Q(flag=True)))) | Q(flag=False),
    'negated': ~(Q(a=1) & Q(b=2)) | Q(flag=True),
    'neg_or': ~(Q(a=1) | Q(b=2)),
    'F_rhs': (Q(a__gt=F('b')) & Q(flag=True)) | Q(flag=False),
    'range': (Q(a__range=(1, 5)) & Q(b__in=[1, 2])) | Q(flag=False),
    'str': (Q(s__startswith='x') & Q(flag=True)) | Q(s__isnull=True),
}
i = 0
for name, q in CASES.items():
    i += 1

    class M(models.Model):
        a = models.IntegerField(null=True)
        b = models.IntegerField(null=True)
        flag = models.BooleanField(default=True)
        s = models.CharField(max_length=9, null=True)

        class Meta:
            app_label = 'rv'
            db_table = 't%d' % i

    c = models.CheckConstraint(check=q, name='c%d' % i)
    with connection.schema_editor() as se:
        se.create_model(M)
    with connection.schema_editor() as se:
        sql = c._get_check_sql(M, se)
    qualified = '"t%d".' % i in sql
    try:
        # A migration adds the constraint to the model state first; _remake_table reads Meta.constraints.
        M._meta.constraints = [c]
        with connection.schema_editor() as se:
            se.add_constraint(M, c)   # table remake on SQLite
        res = 'add_constraint ok; schema: %s\n   inserts: ' % connection.cursor().execute(
            "select sql from sqlite_master where name='t%d'" % i).fetchone()[0].split('CONSTRAINT')[1]
        for row in ['1,2,1,NULL', '99,99,0,NULL', 'NULL,99,1,NULL', "2,2,0,'xx'"]:
            try:
                with transaction.atomic():
                    connection.cursor().execute('INSERT INTO t%d (a,b,flag,s) VALUES (%s)' % (i, row))
                res += '[%s ok] ' % row
            except IntegrityError:
                res += '[%s REJECTED] ' % row
    except Exception as e:
        res = '%s: %s' % (type(e).__name__, e)
    print('%-16s qualified=%s\n   %s\n   %s' % (name, qualified, sql, res))
    apps.all_models['rv'].clear()
