cd /testbed; source /opt/miniconda3/bin/activate testbed
cat > /tmp/j.py <<'E'
import django,json,datetime,uuid
from django.conf import settings
settings.configure(SECRET_KEY='x',INSTALLED_APPS=['django.contrib.admin','django.contrib.auth','django.contrib.contenttypes'],DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}})
django.setup()
from django import forms
from django.db import models
from django.contrib.admin.utils import display_for_field
from django.core.serializers.json import DjangoJSONEncoder
v={'a':'中国','d':datetime.date(2020,1,2)}
f=models.JSONField(encoder=DjangoJSONEncoder)
print('readonly', display_for_field({'a':'中国'},models.JSONField(),'-'), '|', display_for_field(v,f,'-'), '|', display_for_field({'a':object()},models.JSONField(),'-')[:20])
ff=forms.JSONField(encoder=DjangoJSONEncoder)
s=ff.prepare_value(v); print('form',s, ff.clean(s)==json.loads(s), ff.has_changed({'a':'中国'},'{"a": "中国"}'), ff.has_changed({'a':'中国'},'{"a": "\u4e2d\u56fd"}'))
class F(forms.Form): j=forms.JSONField()
print(F(initial={'j':{'a':'中国'}}).as_p())
E
export PYTHONIOENCODING=utf8 LC_ALL=C.UTF-8
echo BASE; python /tmp/j.py 2>&1 | tail -4
git apply /d/django__django-13512.deepseek.diff; echo PATCH; python /tmp/j.py 2>&1 | tail -4
