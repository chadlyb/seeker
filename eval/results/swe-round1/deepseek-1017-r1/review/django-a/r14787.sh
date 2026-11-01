cd /testbed; source /opt/miniconda3/bin/activate testbed
cat > /tmp/m.py <<'E'
from functools import wraps
import inspect
from django.utils.decorators import method_decorator
seen={}
def logger(func):
    @wraps(func)
    def inner(*a,**k):
        seen.update(name=func.__name__,mod=func.__module__,doc=func.__doc__,attr=getattr(func,'tag',None),wrapped=hasattr(func,'__wrapped__'),sig=str(inspect.signature(func)))
        return func(*a,**k)
    return inner
def tag(f):
    f.tag='t'; return f
class T:
    @method_decorator(logger)
    @tag
    def hello(self,x=1):
        "doc"
        return ('hello',self.__class__.__name__,x)
    @method_decorator([logger,logger])
    def two(self): return 2
    @classmethod
    @method_decorator(logger)
    def cm(cls): return cls.__name__
class S(T): pass
print(T().hello(3),seen); print(T().two()); print(S().hello(),T.hello.__name__)
try: print(S.cm())
except Exception as e: print('cm',type(e).__name__,e)
E
run(){ PYTHONPATH=/testbed python /tmp/m.py 2>&1 | tail -4; }
echo BASE; run
git apply /d/django__django-14787.deepseek.diff; echo PATCH; run
M="utils_tests.test_decorators decorators auth_tests generic_views csrf_tests admin_docs"
git apply /d/django__django-14787.test.diff 2>&1; timeout 250 ./tests/runtests.py --parallel 4 $M 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:|ERROR:)' | sed 's/^/PATCH+hidden: /'; git apply -R /d/django__django-14787.test.diff
git apply -R /d/django__django-14787.deepseek.diff; timeout 250 ./tests/runtests.py --parallel 4 $M 2>&1 | grep -E '^(Ran|OK|FAILED|FAIL:|ERROR:)' | sed 's/^/BASE: /'
git apply /d/django__django-14787.gold.diff; echo GOLD; run
