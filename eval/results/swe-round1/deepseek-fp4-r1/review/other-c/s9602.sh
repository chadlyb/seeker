mkdir -p /tmp/l && cd /tmp/l
cat > mod.py <<'P'
import typing, enum
from typing import Literal, List, Union, Optional
class Color(enum.Enum):
    RED=1
@typing.overload
def foo(x: "typing.Literal[True]") -> int: ...
@typing.overload
def foo(x: "typing.Literal[False]") -> str: ...
def foo(x: bool):
    """a func"""
    return 1 if x else "foo"
def bar(a: Literal[1, 'abc', None, b'x'], b: Optional[Literal[True]] = None) -> Literal[0]:
    """bar"""
def en(a: Literal[Color.RED]) -> None:
    """enum"""
def neg(a: Literal[-1]) -> None:
    """negative"""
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

.. py:function:: m1(a: Literal[True, 'x', 1, 1.5, None, b'y'])
.. py:function:: m2(a: typing.Literal['a b'])
.. py:function:: m3(a: te.Literal['q'])
.. py:function:: m4(a: Literal[Color.RED])
.. py:function:: m5(a: Literal[-1])
.. py:function:: m6(a: Literal[Literal['n'], 2])
.. py:function:: m7(a: Union[Literal['u'], List[Literal[True]]])
.. py:function:: m8(a: List['Fwd'])
.. py:function:: m9(a: 'Fwd2')
.. py:function:: m10(a: Annotated[int, 'meta'])
.. py:function:: m11(a: Tuple[1, 2])
.. py:function:: m12(a: Callable[[int], 'Fwd3'])
.. py:data:: d1
   :type: Literal['x']
.. py:function:: m13(a: Optional[None])
.. py:function:: m14(a: NotLiteral['x'])
.. py:function:: m15(a: Dict[str, 'Fwd4'] = None)
.. py:class:: Fwd
.. py:class:: Fwd2
.. py:class:: Fwd3
.. py:class:: Fwd4
R
python -m sphinx -q -n -b html . out 2>&1 | grep -vE 'node class|WARNING: while setting up' | sed 's/.*docstring of //; s/.*index.rst/index.rst/' | cut -c1-140 | sort | uniq
python /rv/s9602show.py
for b in text latex man texinfo; do echo "--- builder $b"; python -m sphinx -q -b $b . out$b 2>&1 | grep -iE 'exception|error' | head -3; done
grep -n "m1(" outtext/index.txt | head -2
grep -n 'desc_sig\|sphinxupquote.*True' outlatex/*.tex | head -2
