cd /testbed; source /opt/miniconda3/bin/activate testbed
cat > /tmp/ad.py <<'E'
import django
from django.conf import settings
settings.configure(INSTALLED_APPS=[],DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}})
django.setup()
from django.db import models
from django.db.migrations.autodetector import MigrationAutodetector as M
from django.db.migrations.questioner import MigrationQuestioner as Q
from django.db.migrations.state import ModelState as S, ProjectState as P
def st(*ms):
    p=P()
    for m in ms: p.add_model(m.clone())
    return p
b=S('b','B',[('id',models.AutoField(primary_key=True))])
a=lambda f:S('a','A',[('id',models.AutoField(primary_key=True)),('f',f)])
fk=lambda **k:models.ForeignKey('b.B',on_delete=models.CASCADE,**k)
for name,o,n in [('null->notnull no default',fk(null=True),fk()),('null->notnull with default',fk(null=True),fk(default=1)),('notnull->null',fk(),fk(null=True))]:
    try:
        r=M(st(b,a(o)),st(b,a(n)),Q())._detect_changes()
        print(name,'OK deps',r['a'][0].dependencies)
    except Exception as e: print(name,'CRASH',type(e).__name__,e)
E
echo QWEN; echo ZGlmZiAtLWdpdCBhL2RqYW5nby9kYi9taWdyYXRpb25zL2F1dG9kZXRlY3Rvci5weSBiL2RqYW5nby9kYi9taWdyYXRpb25zL2F1dG9kZXRlY3Rvci5weQppbmRleCAwZGMxYzc3YzUzLi5iNTIwNWJiYjA1IDEwMDY0NAotLS0gYS9kamFuZ28vZGIvbWlncmF0aW9ucy9hdXRvZGV0ZWN0b3IucHkKKysrIGIvZGphbmdvL2RiL21pZ3JhdGlvbnMvYXV0b2RldGVjdG9yLnB5CkBAIC05NjMsNiArOTYzLDEwIEBAIGNsYXNzIE1pZ3JhdGlvbkF1dG9kZXRlY3RvcjoKICAgICAgICAgICAgICAgICAgICAgICAgICAgICBwcmVzZXJ2ZV9kZWZhdWx0ID0gRmFsc2UKICAgICAgICAgICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgICAgICAgICAgIGZpZWxkID0gbmV3X2ZpZWxkCisgICAgICAgICAgICAgICAgICAgIGRlcGVuZGVuY2llcyA9IFtdCisgICAgICAgICAgICAgICAgICAgICMgRGVwZW5kZW5jaWVzIGZvciB0aGUgYWx0ZXJlZCBmaWVsZC4KKyAgICAgICAgICAgICAgICAgICAgaWYgZmllbGQucmVtb3RlX2ZpZWxkIGFuZCBmaWVsZC5yZW1vdGVfZmllbGQubW9kZWw6CisgICAgICAgICAgICAgICAgICAgICAgICBkZXBlbmRlbmNpZXMuZXh0ZW5kKHNlbGYuX2dldF9kZXBlbmRlbmNpZXNfZm9yX2ZvcmVpZ25fa2V5KGZpZWxkKSkKICAgICAgICAgICAgICAgICAgICAgc2VsZi5hZGRfb3BlcmF0aW9uKAogICAgICAgICAgICAgICAgICAgICAgICAgYXBwX2xhYmVsLAogICAgICAgICAgICAgICAgICAgICAgICAgb3BlcmF0aW9ucy5BbHRlckZpZWxkKApAQCAtOTcwLDcgKzk3NCw4IEBAIGNsYXNzIE1pZ3JhdGlvbkF1dG9kZXRlY3RvcjoKICAgICAgICAgICAgICAgICAgICAgICAgICAgICBuYW1lPWZpZWxkX25hbWUsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgZmllbGQ9ZmllbGQsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgcHJlc2VydmVfZGVmYXVsdD1wcmVzZXJ2ZV9kZWZhdWx0LAotICAgICAgICAgICAgICAgICAgICAgICAgKQorICAgICAgICAgICAgICAgICAgICAgICAgKSwKKyAgICAgICAgICAgICAgICAgICAgICAgIGRlcGVuZGVuY2llcz1kZXBlbmRlbmNpZXMsCiAgICAgICAgICAgICAgICAgICAgICkKICAgICAgICAgICAgICAgICBlbHNlOgogICAgICAgICAgICAgICAgICAgICAjIFdlIGNhbm5vdCBhbHRlciBiZXR3ZWVuIG0ybSBhbmQgY29uY3JldGUgZmllbGRzCg== | base64 -d | git apply && python /tmp/ad.py; git checkout -q .
echo DEEPSEEK; git apply /d/django__django-11740.deepseek.diff && python /tmp/ad.py
echo ONE-WORD field-to-new_field; sed -i 's/if field.remote_field and field.remote_field.model:/if new_field.remote_field and new_field.remote_field.model:/; s/self._get_dependencies_for_foreign_key(field))$/self._get_dependencies_for_foreign_key(new_field))/' django/db/migrations/autodetector.py; git diff --stat -- django/db/migrations/autodetector.py | tail -1; python /tmp/ad.py
