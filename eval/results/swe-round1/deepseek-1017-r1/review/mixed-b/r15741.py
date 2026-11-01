import datetime, django
from django.conf import settings
settings.configure(USE_L10N=True,USE_TZ=False,LANGUAGE_CODE='de',USE_I18N=True,TEMPLATES=[{'BACKEND':'django.template.backends.django.DjangoTemplates'}])
django.setup()
from django.utils import formats, translation
from django.utils.functional import lazystr, lazy
from django.utils.translation import gettext_lazy as _
from django.template import Template, Context
d=datetime.datetime(2022,1,2,3,4)
print(repr(formats.get_format(lazystr('DATE_FORMAT'))), repr(formats.get_format('DATE_FORMAT')))
print(repr(formats.get_format(lazystr('Y-m-d'))), type(formats.get_format(lazystr('Y-m-d'))))
print(Template("{{ d|date:f }}|{{ d|time:f2 }}").render(Context({'d':d,'f':_('Y-m-d'),'f2':_('H:i')})))
print(formats.date_format(d,lazystr('DATE_FORMAT')), formats.date_format(d,lazystr('Y')), formats.time_format(d,lazystr('H')))
print(formats.number_format(1234.5, use_l10n=True), formats.get_format(lazystr('DECIMAL_SEPARATOR')))
print([k for k in formats._format_cache if not type(k[0]) is str])
print(repr(formats.get_format(lazystr('DATE_INPUT_FORMATS')))[:80])
