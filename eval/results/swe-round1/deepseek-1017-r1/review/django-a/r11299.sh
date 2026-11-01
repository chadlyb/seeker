cd /testbed; source /opt/miniconda3/bin/activate testbed
mkdir -p tests/zz; touch tests/zz/__init__.py
cat > tests/zz/models.py <<'E'
from django.db import models
class M(models.Model):
    a=models.IntegerField(null=True); b=models.IntegerField(null=True); flag=models.BooleanField(default=False)
E
cat > tests/zz/tests.py <<'E'
from django.db import connection, models
from django.db.models import Q,F
from django.db import migrations
from django.test import TransactionTestCase
from django.db.migrations.state import ProjectState
from .models import M
CASES={
 'issue':Q(flag=True,a__isnull=False)|Q(flag=False),
 'F-nested':Q(Q(a__gt=F('b'),flag=True)|Q(flag=False)),
 'neg':~Q(Q(a=1,b=2)|Q(flag=True)),
 'deep':Q(Q(Q(a=1)|Q(b=2),flag=True)|Q(Q(a=3,b=4)|Q(flag=False))),
}
class T(TransactionTestCase):
    available_apps=['zz']
    def test(self):
        for n,q in CASES.items():
            c=models.CheckConstraint(check=q,name='c_'+n.replace('-','_'))
            with connection.schema_editor(collect_sql=True) as e: s=c._get_check_sql(M,e)
            print(n,s, 'QUALIFIED' if 'zz_m' in s else 'clean')
            with connection.schema_editor() as e:
                e.create_model(type('Tmp'+n.replace('-','_'),(models.Model,),{'__module__':'zz.models','a':models.IntegerField(null=True),'b':models.IntegerField(null=True),'flag':models.BooleanField(default=False),'Meta':type('Meta',(),{'app_label':'zz','constraints':[c]})}))
            print(' create ok')
        qs=M.objects.filter(Q(Q(a=1,b=2)|Q(flag=True)))
        print('normal qs',str(qs.query).split('WHERE')[1])
E
out(){ timeout 100 ./tests/runtests.py zz 2>&1 | grep -E '^(issue|F-nested|neg|deep| create|normal|OK|FAILED|[A-Za-z]*Error)' | cut -c1-230; }
echo BASE; out
git apply /d/django__django-11299.deepseek.diff; echo PATCH; out
git apply /d/django__django-11299.test.diff; timeout 300 ./tests/runtests.py --parallel 4 queries migrations constraints 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:|ERROR:)' | sed 's/^/PATCH+hidden: /'
