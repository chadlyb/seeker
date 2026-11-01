cd /testbed; source /opt/miniconda3/bin/activate testbed
cat > /tmp/test_x.py <<'E'
E
mkdir -p tests/zz; touch tests/zz/__init__.py
cat > tests/zz/models.py <<'E'
from django.db import models
class P(models.Model):
    name=models.CharField(max_length=50)
class C(models.Model):
    p=models.ForeignKey(P,on_delete=models.CASCADE)
    name=models.CharField(max_length=50)
E
cat > tests/zz/tests.py <<'E'
from django.contrib.admin import ModelAdmin, site
from django.test import TestCase
from .models import P,C
class T(TestCase):
    def test(self):
        p=P.objects.create(name='Acme'); C.objects.create(p=p,name='North office'); C.objects.create(p=p,name='South office')
        q=P.objects.create(name='North South'); 
        ma=ModelAdmin(P,site); ma.search_fields=('name','c__name')
        for term in ['North','North office','North South','  ','"North office"','Acme North', "a b c d e f"]:
            qs,d=ma.get_search_results(None,P.objects.all(),term)
            print(repr(term),'names',sorted(x.name for x in qs),'joins',str(qs.query).count('JOIN'),'dups',d)
E
out() { timeout 100 ./tests/runtests.py zz 2>&1 | grep -E "^'|^\"|^(FAILED|OK)"; }
echo BASE; out
git apply /d/django__django-15022.deepseek.diff; echo PATCH; out
timeout 300 ./tests/runtests.py admin_changelist 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:)' | sed 's/^/ base-tests: /'
git apply /d/django__django-15022.test.diff; timeout 300 ./tests/runtests.py admin_changelist 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:)' | sed 's/^/ hidden-tests: /'; git apply -R /d/django__django-15022.test.diff
git apply -R /d/django__django-15022.deepseek.diff; git apply /d/django__django-15022.gold.diff; echo GOLD; out
timeout 300 ./tests/runtests.py admin_changelist 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:)' | sed 's/^/ base-tests: /'
