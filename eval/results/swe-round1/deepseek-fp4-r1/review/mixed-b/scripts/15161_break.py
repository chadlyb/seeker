# Pickle querysets that hold Exists/Subquery, and list deconstruct paths for every expression.
import pickle
import django
from django.conf import settings
settings.configure(DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}},
                   INSTALLED_APPS=[], DEFAULT_AUTO_FIELD='django.db.models.AutoField')
django.setup()
from django.db import models, connection
from django.db.models import *
from django.db.models import expressions as E
from django.db.migrations.writer import MigrationWriter
from django.test.utils import CaptureQueriesContext


class Thing(models.Model):
    n = models.IntegerField(default=0)

    class Meta:
        app_label = 'rv'


with connection.schema_editor() as se:
    se.create_model(Thing)
Thing.objects.create(n=1)


def trial(label, make):
    with CaptureQueriesContext(connection) as c:
        try:
            data = pickle.dumps(make())
            print(f'{label}: pickled ok, {len(data)} bytes, {len(c)} queries run during pickle')
            return data
        except Exception as e:
            print(f'{label}: {type(e).__name__}: {e}')


inner_plain = Thing.objects.filter(n=1)
inner_outer = Thing.objects.filter(pk=OuterRef('pk'))
trial('query with Exists(no OuterRef)', lambda: Thing.objects.annotate(x=Exists(inner_plain)).query)
trial('query with Subquery(no OuterRef)', lambda: Thing.objects.annotate(x=Subquery(inner_plain.values('n'))).query)
trial('query with Exists(OuterRef)', lambda: Thing.objects.annotate(x=Exists(inner_outer)).query)
trial('query with Subquery(OuterRef)', lambda: Thing.objects.annotate(x=Subquery(inner_outer.values('n'))).query)
trial('queryset with filter(Exists(OuterRef))', lambda: Thing.objects.filter(Exists(inner_outer)))
trial('Q(Exists(OuterRef))', lambda: Q(Exists(inner_outer)))

print('--- deconstruct paths')
samples = {
    'Expression': lambda: Expression(),
    'F': lambda: F('n'),
    'OuterRef': lambda: OuterRef('n'),
    'Func': lambda: Func(F('n')),
    'Value': lambda: Value(1),
    'ExpressionList': lambda: E.ExpressionList(F('n')),
    'ExpressionWrapper': lambda: ExpressionWrapper(F('n'), output_field=IntegerField()),
    'When': lambda: When(n=1, then=Value(2)),
    'Case': lambda: Case(When(n=1, then=Value(2))),
    'Subquery': lambda: Subquery(inner_plain),
    'Exists': lambda: Exists(inner_plain),
    'OrderBy': lambda: OrderBy(F('n')),
    'Window': lambda: Window(Func(F('n'))),
    'WindowFrame': lambda: WindowFrame(),
    'RowRange': lambda: RowRange(),
    'ValueRange': lambda: ValueRange(),
    'Col(not exported)': lambda: E.Col('t', models.IntegerField()),
}
for k, mk in samples.items():
    try:
        o = mk()
        if not hasattr(o, 'deconstruct'):
            print(f'{k}: no deconstruct')
            continue
        p = o.deconstruct()[0]
        try:
            s = MigrationWriter.serialize(o)[0]
        except Exception as e:
            s = f'SERIALIZE {type(e).__name__}: {str(e)[:70]}'
        print(f'{k}: {p} | {s}')
    except Exception as e:
        print(f'{k}: {type(e).__name__}: {e}')
print('--- Window with a real aggregate')
w = Window(Sum('n'), partition_by=F('n'), order_by=F('n').desc(), frame=RowRange(start=-1))
print(w.deconstruct()[0], '|', MigrationWriter.serialize(w)[0])
