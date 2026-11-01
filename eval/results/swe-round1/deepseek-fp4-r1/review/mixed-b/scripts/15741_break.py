# get_format and date filters with lazy and odd format arguments.
import datetime
import django
from django.conf import settings
settings.configure(USE_I18N=True, USE_L10N=True, LANGUAGE_CODE='de', USE_TZ=False,
                   TEMPLATES=[{'BACKEND': 'django.template.backends.django.DjangoTemplates'}])
django.setup()
from django.utils import formats, translation
from django.utils.functional import lazystr
from django.utils.translation import gettext_lazy as _
from django.utils.safestring import mark_safe
from django.template import engines

d = datetime.datetime(2022, 6, 1, 14, 30, 5)


def t(label, fn):
    try:
        print(label, '=>', repr(fn()))
    except Exception as e:
        print(label, '=> EXC', type(e).__name__, e)


for en in ('DATE_FORMAT', 'SHORT_DATE_FORMAT', 'DECIMAL_SEPARATOR', 'DATE_INPUT_FORMATS', 'NOT_A_FORMAT', 'Y-m-d'):
    t(f'get_format(lazy {en})', lambda: formats.get_format(lazystr(en)))
    t(f'get_format(str  {en})', lambda: formats.get_format(en))
t('date_format lazy Y-m-d', lambda: formats.date_format(d, lazystr('Y-m-d')))
t('time_format lazy H:i', lambda: formats.time_format(d, lazystr('H:i')))
t('gettext_lazy format', lambda: formats.date_format(d, _('DATE_FORMAT')))
t('SafeString', lambda: formats.get_format(mark_safe('DATE_FORMAT')))
t('None', lambda: formats.get_format(None))
e = engines['django']
for tpl in ['{{ d|date:_("Y-m-d") }}', '{{ d|date:_("DATE_FORMAT") }}', '{{ d|time:_("H:i") }}',
            '{{ d|date:f }}', '{{ d|date:"SHORT_DATE_FORMAT" }}']:
    t(tpl, lambda: e.from_string('{% load i18n %}' + tpl).render({'d': d, 'f': lazystr('Y')}))
t('cache key types', lambda: sorted({type(k[0]).__name__ for k in formats._format_cache}))
with translation.override('en'):
    t('en lazy DATE_FORMAT', lambda: formats.get_format(lazystr('DATE_FORMAT')))
