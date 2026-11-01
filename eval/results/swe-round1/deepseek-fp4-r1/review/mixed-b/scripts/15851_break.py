# Argument order built by the PostgreSQL dbshell client.
from django.conf import settings
settings.configure()
from django.db.backends.postgresql.client import DatabaseClient as C

for s, p in [({'NAME': 'db'}, ['-c', 'select 1']),
             ({'NAME': 'db', 'USER': 'u', 'HOST': 'h', 'PORT': '5'}, ['-c', 'select 1']),
             ({'NAME': 'db'}, []),
             ({'OPTIONS': {'service': 'svc'}}, ['-c', 'select 1']),
             ({}, ['-c', 'select 1']),
             ({'NAME': 'db'}, ['--', 'x']),
             ({'NAME': 'db', 'OPTIONS': {'passfile': '/p', 'sslmode': 'require'}, 'PASSWORD': 'pw'}, ['-X'])]:
    print(s, p, '=>', C.settings_to_cmd_args_env(s, p))
