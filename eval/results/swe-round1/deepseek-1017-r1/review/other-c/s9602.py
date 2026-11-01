import sys
from sphinx.domains.python import _parse_annotation
from sphinx import addnodes
from docutils import nodes
print(sys.version)
cases = [
 "Literal[True, False]","typing.Literal[0, 1, 'abc']","Literal[-1]","Literal[+1, -2]",
 "Dict[Literal[-1], str]","Tuple[Literal[-1], int]","Union[Literal[-1], int, str]",
 "Tuple[Literal[Foo.BAR], int]","Dict[Literal[Foo.BAR], str]","Tuple[Literal[a.b.c], int, str]",
 "Dict[Literal[Color.RED, Color.BLUE], MyClass]","Literal[Foo.BAR] | int","Literal[-1] | int", "Literal[-1] | None",
 "Callable[[Literal[-1]], int]","Tuple[Literal[-1, -2], Foo, Bar, Baz]",
 "Literal[None]","Literal[b'x']","Literal[1.5]","Literal['a b']","Literal[Literal['a'], 'b']",
 "Annotated[int, 'doc']","List[Literal['a']]","Foo[1]","Literal","Literal[...]","Literal[-x]","Literal[()]",
 "Optional[Literal['a','b']]","t.Literal['a']","Literal[1+2]","None",
]
for a in cases:
    try:
        r=_parse_annotation(a,None) if False else None
    except Exception as e: pass
class E: 
    class config: python_use_unqualified_type_names=False
    ref_context={}
import warnings; warnings.simplefilter('ignore')
class Cfg: python_use_unqualified_type_names=False
class Env:
    config=Cfg(); ref_context={}
env=Env()
for a in cases:
    try:
        r=_parse_annotation(a,env)
        out=[]
        for n in r:
            if isinstance(n,addnodes.pending_xref): out.append("X<%s>"%n['reftarget'])
            elif isinstance(n,addnodes.desc_sig_punctuation): out.append(n.astext())
            else: out.append("T<%s>"%n.astext())
        print(a,'=>',' '.join(out))
    except Exception as e:
        print(a,'EXC',repr(e))
