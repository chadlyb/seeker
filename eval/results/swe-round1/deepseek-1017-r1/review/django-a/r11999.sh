cd /testbed; source /opt/miniconda3/bin/activate testbed
cat > /tmp/d.py <<'E'
import django
from django.conf import settings
settings.configure(INSTALLED_APPS=[],DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}})
django.setup()
from django.db import models
C=[('a','A')]
class Direct(models.Model):
    f=models.CharField(max_length=9,choices=C)
    def get_f_display(self): return 'custom'
    class Meta: app_label='x'
class AbsO(models.Model):
    f=models.CharField(max_length=9,choices=C)
    def get_f_display(self): return 'custom'
    class Meta: app_label='x'; abstract=True
class ChildOfAbsO(AbsO):
    class Meta: app_label='x'
class Mixin:
    def get_f_display(self): return 'custom'
class WithMixin(Mixin,models.Model):
    f=models.CharField(max_length=9,choices=C)
    class Meta: app_label='x'
class Abs(models.Model):
    f=models.CharField(max_length=9,choices=C)
    class Meta: app_label='x'; abstract=True
class Extended(Abs):
    f=models.CharField(max_length=9,choices=C+[('b','B')])
    class Meta: app_label='x'
class Plain(Abs):
    class Meta: app_label='x'
print('direct override      ',Direct(f='a').get_f_display())
print('abstract-parent over ',ChildOfAbsO(f='a').get_f_display())
print('mixin override       ',WithMixin(f='a').get_f_display())
print('child extends choices',Extended(f='b').get_f_display(),'(want B)')
print('plain inherited      ',Plain(f='a').get_f_display(),'(want A)')
E
echo BASE; python /tmp/d.py
git apply /d/django__django-11999.deepseek.diff; echo PATCH; python /tmp/d.py; git apply /d/django__django-11999.test.diff; timeout 200 ./tests/runtests.py model_fields 2>&1 | grep -E '^(Ran|OK|FAILED)'; git apply -R /d/django__django-11999.test.diff; git apply -R /d/django__django-11999.deepseek.diff
git apply /d/django__django-11999.gold.diff; echo GOLD; python /tmp/d.py
