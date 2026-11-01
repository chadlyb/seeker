import django
from django.conf import settings
settings.configure(INSTALLED_APPS=[], DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}})
django.setup()
from django.db import models


def show(label, f):
    try:
        print(label, repr(f()))
    except Exception as e:
        print(label, 'EXC', type(e).__name__, e)


class FooBar(models.Model):
    foo_bar = models.IntegerField(choices=[(1, 'foo'), (2, 'bar')])

    def get_foo_bar_display(self):
        return 'something'

    def __str__(self):
        return self.get_foo_bar_display()

    class Meta:
        app_label = 't'


show('A override (expect something):', lambda: str(FooBar(foo_bar=1)))


class Par(models.Model):
    foo = models.CharField(max_length=2, choices=[('A', 'output1'), ('B', 'output2')])

    class Meta:
        abstract = True
        app_label = 't'


class Child(Par):
    foo = models.CharField(max_length=2, choices=[('A', 'output1'), ('B', 'output2'), ('C', 'output3')])

    class Meta:
        app_label = 't'


show('B abstract parent, child adds choice C (expect output3):', lambda: Child(foo='C').get_foo_display())
show('B2 value A (expect output1):', lambda: Child(foo='A').get_foo_display())


class Par2(models.Model):
    foo = models.CharField(max_length=2, choices=[('A', 'parent')])

    class Meta:
        abstract = True
        app_label = 't'


class Child2(Par2):
    foo = models.CharField(max_length=2, choices=[('A', 'child')])

    class Meta:
        app_label = 't'


show('C child relabels A (expect child):', lambda: Child2(foo='A').get_foo_display())


class Mixin:
    def get_bar_display(self):
        return 'mixin'


class M(Mixin, models.Model):
    bar = models.CharField(max_length=2, choices=[('A', 'x')])

    class Meta:
        app_label = 't'


show('D plain mixin override (expect mixin):', lambda: M(bar='A').get_bar_display())


class P3(models.Model):
    baz = models.CharField(max_length=2, choices=[('A', 'x')])

    def get_baz_display(self):
        return 'custom:' + self._get_FIELD_display(self._meta.get_field('baz'))

    class Meta:
        abstract = True
        app_label = 't'


class C3(P3):
    class Meta:
        app_label = 't'


show('E abstract parent override, inherited field (expect custom:x):', lambda: C3(baz='A').get_baz_display())
