# Check that clear_cache resets get_swappable_settings_name.
import django
from django.conf import settings
settings.configure(INSTALLED_APPS=['django.contrib.auth', 'django.contrib.contenttypes'], AUTH_USER_MODEL='auth.User')
django.setup()
from django.apps import apps
from django.apps.registry import Apps

g = apps.get_swappable_settings_name
print('first', g('auth.user'), 'cache size', g.cache_info().currsize)
apps.clear_cache()
print('after clear, cache size', g.cache_info().currsize)
print('auth.user / auth.group', g('auth.user'), g('auth.group'))
settings.AUTH_USER_MODEL = 'auth.Group'
print('setting changed, no clear:', g('auth.user'), g('auth.group'))
apps.clear_cache()
print('setting changed, after clear:', g('auth.user'), g('auth.group'))
a = Apps(installed_apps=())
a.clear_cache()
print('fresh Apps before ready: clear ok, lookup', a.get_swappable_settings_name('x.y'))
a.clear_cache()
print('fresh Apps size after clear', a.get_swappable_settings_name.cache_info().currsize)
