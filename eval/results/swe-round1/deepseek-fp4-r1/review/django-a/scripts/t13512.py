import json
import uuid

import django
from django.conf import settings
settings.configure(INSTALLED_APPS=[], DATABASES={'default': {'ENGINE': 'django.db.backends.sqlite3', 'NAME': ':memory:'}})
django.setup()
from django import forms
from django.contrib.admin.utils import display_for_field
from django.db import models

f = models.JSONField()
print('readonly admin display :', display_for_field({'a': '你好'}, f, '-'))
print('readonly admin str     :', display_for_field('中国', f, '-'))
ff = forms.JSONField()
print('edit form prepare_value:', ff.prepare_value({'a': '你好'}))


class Frm(forms.Form):
    j = forms.JSONField()


print('rendered bound field   :', Frm(initial={'j': {'a': '你好'}})['j'].as_textarea()[:90])
print('has_changed same value :', ff.has_changed({'a': '你好'}, '{"a": "你好"}'))


class Enc(json.JSONEncoder):
    def default(self, o):
        return str(o)


try:
    print('display custom encoder :', display_for_field({'u': uuid.UUID(int=0), 'z': 'é'}, models.JSONField(encoder=Enc), '-'))
except Exception as e:
    print('display custom encoder : EXC', type(e).__name__, e)
s = ff.prepare_value({'a': '\ud83d'})
print('lone surrogate         :', ascii(s))
try:
    s.encode('utf-8')
    print('lone surrogate utf-8   : OK')
except Exception as e:
    print('lone surrogate utf-8   : EXC', type(e).__name__)
