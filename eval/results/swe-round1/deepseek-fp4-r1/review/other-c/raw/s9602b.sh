sed -n '/sys.version_info < (3, 8)/,/raise SyntaxError/p' sphinx/domains/python.py | head -12
cat > /tmp/d.py <<'P'
import warnings; warnings.simplefilter('ignore')
from sphinx.domains.python import _parse_annotation
from sphinx.addnodes import pending_xref
class Env:
    class config: python_use_unqualified_type_names=False
    ref_context={}
def d(a):
    out=[]
    for n in _parse_annotation(a, Env):
        if isinstance(n,pending_xref): out.append('XREF(%s)'%n['reftarget'])
        else: out.append('%s:%s'%(type(n).__name__,n.astext()))
    return ' '.join(out)
for a in ["List['Fwd']","'Fwd'","Callable[[int], 'Fwd']","Dict[str, 'Fwd']","Optional['Fwd']","Literal['a']","Literal[True]","Literal[1]","Literal[None]","Literal[1.5]","Literal[Color.RED]","typing.Literal[Color.RED]","Annotated[int, 'meta']","Literal['a'] | int","List[None]","None"]:
    try: print(a.ljust(28),d(a))
    except Exception as e: print(a.ljust(28),'EXC',type(e).__name__,e)
P
python /tmp/d.py
mkdir -p /tmp/l2 && cd /tmp/l2
cat > mod.py <<'P'
import enum, typing
class Color(enum.Enum):
    """c"""
    RED=1
def en(a: "typing.Literal[Color.RED]") -> None:
    """enum via string annotation, the form the issue uses"""
def fw(a: "typing.List['Color']") -> None:
    """forward ref string"""
P
cat > conf.py <<'P'
import sys; sys.path.insert(0,'.')
extensions=['sphinx.ext.autodoc']
nitpicky=True
P
cat > index.rst <<'R'
t
=
.. automodule:: mod
   :members:
R
python -m sphinx -q -n -b html . out 2>&1 | grep -E 'reference target|Exception' | sed 's/.*docstring of //' | cut -c1-120
