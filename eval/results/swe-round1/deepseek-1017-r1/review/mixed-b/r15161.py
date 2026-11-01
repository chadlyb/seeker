import pickle, django
from django.conf import settings
settings.configure(DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}})
django.setup()
from django.db import models
from django.db.models import *
from django.db.migrations.writer import MigrationWriter
import django.db.models as m
for n,o in [('Expression',Expression()),('OuterRef',OuterRef('a')),('Func',Func(F('a'))),('Value',Value(1)),('ExpressionList',ExpressionList(F('a'))),
 ('ExpressionWrapper',ExpressionWrapper(F('a'),output_field=IntegerField())),('When',When(a=1,then=2)),('Case',Case(When(a=1,then=2))),('OrderBy',OrderBy(F('a'))),
 ('Window',Window(Sum('a'))),('WindowFrame',WindowFrame(1,2)),('RowRange',RowRange(1,2)),('ValueRange',ValueRange(1,2)),('Subquery_skip',F('x'))]:
    p,a,k=o.deconstruct()
    r=eval(p.replace('django.db.models.','m.'))(*a,**k)
    s,imp=MigrationWriter.serialize(o)
    q=pickle.loads(pickle.dumps(o))
    print(n,p,'roundtrip_eq',r==o,'pickle_eq',q==o,s[:70],imp)
class Sub(Func): pass
print('subclass',Sub(F('a')).deconstruct()[0])
class R2(RowRange): pass
print('subclass2',R2(1,2).deconstruct()[0])
print('Ref', )
from django.db.models.functions import Coalesce
print(Coalesce('a','b').deconstruct()[0])
print('rsolved', type(OuterRef('a')).__mro__[1].__name__, OuterRef(OuterRef('a')).deconstruct())
