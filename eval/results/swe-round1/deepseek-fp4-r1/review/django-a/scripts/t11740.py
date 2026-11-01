# Autodetector scenarios: which dependencies does generate_altered_fields produce?
import django
from django.conf import settings
settings.configure(INSTALLED_APPS=[], DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}}, AUTH_USER_MODEL='auth.User')
django.setup()
from django.db import models
from django.db.migrations.autodetector import MigrationAutodetector as MA
from django.db.migrations.graph import MigrationGraph
from django.db.migrations.migration import Migration
from django.db.migrations.questioner import MigrationQuestioner
from django.db.migrations.state import ModelState, ProjectState


def st(*ms):
    p = ProjectState()
    for m in ms:
        p.add_model(m.clone())
    return p


def go(name, before, after, graph=None):
    print('==', name)
    try:
        ch = MA(st(*before), st(*after), MigrationQuestioner({'ask_rename': False, 'ask_rename_model': False}))._detect_changes(graph=graph)
        for app, migs in sorted(ch.items()):
            for m in migs:
                print('  %s.%s ops=%s deps=%s' % (app, m.name, [type(o).__name__ for o in m.operations], sorted(m.dependencies)))
    except Exception as e:
        print('  EXC', type(e).__name__, e)


ID = ('id', models.AutoField(primary_key=True))
A = ModelState('a', 'Author', [ID])
B = ModelState('b', 'Book', [ID, ('author', models.UUIDField(null=True))])
Bfk = ModelState('b', 'Book', [ID, ('author', models.ForeignKey('a.Author', models.SET_NULL, null=True))])
U = ModelState('auth', 'User', [ID])
go('1 uuid->fk other app (the issue)', [A, B], [A, Bfk])
go('2 uuid->fk to swappable user', [A, U, B], [A, U, ModelState('b', 'Book', [ID, ('author', models.ForeignKey(settings.AUTH_USER_MODEL, models.SET_NULL, null=True))])])
C = ModelState('c', 'Other', [ID])
go('3 fk retarget a->c', [A, C, Bfk], [A, C, ModelState('b', 'Book', [ID, ('author', models.ForeignKey('c.Other', models.SET_NULL, null=True))])])
go('4 same target, on_delete change', [A, Bfk], [A, ModelState('b', 'Book', [ID, ('author', models.ForeignKey('a.Author', models.CASCADE, null=True))])])
# Same target, to_field points at a field added in the same run in the other app.
A2 = ModelState('a', 'Author', [ID, ('slug', models.SlugField(unique=True, default='x'))])
Bto = ModelState('b', 'Book', [ID, ('author', models.ForeignKey('a.Author', models.SET_NULL, null=True, to_field='slug'))])
go('5 same target, to_field=new field in other app', [A, Bfk], [A2, Bto])
# M2M keeps target; through moves to a new model in another app.
T0 = ModelState('b', 'OldT', [ID, ('b', models.ForeignKey('b.Book2', models.CASCADE)), ('a', models.ForeignKey('a.Author', models.CASCADE))])
Tn = ModelState('c', 'NewT', [ID, ('b', models.ForeignKey('b.Book2', models.CASCADE)), ('a', models.ForeignKey('a.Author', models.CASCADE))])


def Bm(t):
    return ModelState('b', 'Book2', [ID, ('authors', models.ManyToManyField('a.Author', through=t))])


go('6 m2m same target, through -> new model in other app', [A, T0, Bm('b.OldT')], [A, T0, Tn, Bm('c.NewT')])
# Mutual alteration on same targets: does an unconditional dependency cause a cycle?
X0 = ModelState('x', 'X', [ID, ('y', models.ForeignKey('y.Y', models.CASCADE, null=True))])
Y0 = ModelState('y', 'Y', [ID, ('x', models.ForeignKey('x.X', models.CASCADE, null=True))])
X1 = ModelState('x', 'X', [ID, ('y', models.ForeignKey('y.Y', models.SET_NULL, null=True))])
Y1 = ModelState('y', 'Y', [ID, ('x', models.ForeignKey('x.X', models.SET_NULL, null=True))])
go('7 mutual same-target alter', [X0, Y0], [X1, Y1])
XU = ModelState('x', 'X', [ID, ('y', models.IntegerField(null=True))])
YU = ModelState('y', 'Y', [ID, ('x', models.IntegerField(null=True))])
go('8 mutual int->fk', [XU, YU], [X1, Y1])
go('9 int->fk to new model in other app', [A, B], [A, ModelState('c', 'New', [ID]), ModelState('b', 'Book', [ID, ('author', models.ForeignKey('c.New', models.SET_NULL, null=True))])])
go('10 int->fk to new model in same app', [B], [ModelState('b', 'New', [ID]), ModelState('b', 'Book', [ID, ('author', models.ForeignKey('b.New', models.SET_NULL, null=True))])])
g = MigrationGraph()
g.add_node(('a', '0001_initial'), Migration('0001_initial', 'a'))
g.add_node(('a', '0002_more'), Migration('0002_more', 'a'))
g.add_dependency(None, ('a', '0002_more'), ('a', '0001_initial'))
g.add_node(('b', '0001_initial'), Migration('0001_initial', 'b'))
go('11 uuid->fk, graph with leaf a.0002', [A, B], [A, Bfk], graph=g)
go('12 same target, to_field=existing slug, graph leaf a.0002', [A2, Bfk], [A2, Bto], graph=g)
go('13 same target, to_field=new slug, graph leaf a.0002', [A, Bfk], [A2, Bto], graph=g)
