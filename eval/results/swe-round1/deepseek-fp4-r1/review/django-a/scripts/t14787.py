from functools import wraps

import django
from django.conf import settings
settings.configure()
django.setup()
from django.utils.decorators import method_decorator

seen = {}


def rec(func):
    @wraps(func)
    def inner(*a, **k):
        seen.update(
            name=getattr(func, '__name__', None), mod=getattr(func, '__module__', None),
            doc=getattr(func, '__doc__', None), attr=getattr(func, 'marker', None),
            wrapped=hasattr(func, '__wrapped__'),
        )
        return func(*a, **k)
    return inner


def other(func):
    @wraps(func)
    def inner(*a, **k):
        return 'other:' + func(*a, **k)
    return inner


class T:
    @method_decorator(rec)
    def hello(self):
        "doc"
        return 'hi'

    @method_decorator([rec, other])
    def two(self):
        return 'two'

    @method_decorator(rec)
    @classmethod
    def cm(cls):
        return 'cm'

    @method_decorator(rec)
    @staticmethod
    def sm():
        return 'sm'


def run(label, fn):
    seen.clear()
    try:
        print(label, repr(fn()), seen)
    except Exception as e:
        print(label, 'EXC', type(e).__name__, e)


run('plain', lambda: T().hello())
run('list', lambda: T().two())
run('classmethod via inst', lambda: T().cm())
run('staticmethod via inst', lambda: T().sm())
print('name kept', T.hello.__name__, T.hello.__doc__)


def marked(self):
    return 1


marked.marker = 'M'


class U:
    meth = method_decorator(rec)(marked)


run('function attribute', lambda: U().meth())


class Desc:
    def __get__(self, o, t):
        return lambda: 'bound'


class V:
    meth = method_decorator(rec)(Desc())


run('descriptor object', lambda: V().meth())


@method_decorator(rec, name='get')
class W:
    def get(self):
        return 'g'


run('class form', lambda: W().get())
