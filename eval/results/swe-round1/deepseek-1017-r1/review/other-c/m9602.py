import random, warnings, subprocess, sys, json
warnings.simplefilter('ignore')
from sphinx.domains.python import _parse_annotation
from sphinx import addnodes
class Cfg: python_use_unqualified_type_names=False
class Env:
    config=Cfg(); ref_context={}
env=Env()
def check(a):
    bad=[]
    for n in _parse_annotation(a,env):
        if not isinstance(n,(addnodes.pending_xref,addnodes.desc_sig_punctuation)):
            t=n.astext()
            if t[:1] in 'NG' or t in('Callable','Literal'): bad.append(t)
    return bad
if len(sys.argv)>1:
    print(json.dumps(check(sys.argv[1]))); sys.exit()
R=random.Random(11)
names=['int','str','float','Foo','Bar','MyClass','bytes']
names=['N'+n for n in names]
def lit():
    k=[]
    for _ in range(R.randint(1,4)):
        c=R.random()
        if c<.4: k.append('-%d'%R.randint(0,9))
        elif c<.8: k.append('Color.RED' if R.random()<.5 else 'a.b.c')
        else: k.append("'x'")
    return 'Literal[%s]'%', '.join(k)
def typ(d=0):
    c=R.random()
    if d>2 or c<.35: return R.choice(names)
    if c<.65: return lit()
    return R.choice(['GDict','GTuple','GUnion','GOptional'])+'[%s]'%', '.join(typ(d+1) for _ in range(R.randint(1,3)))
seen={}
for i in range(60000):
    a=typ()
    if 'Literal[' not in a or a in seen: continue
    seen[a]=check(a)
badl=sorted([a for a,b in seen.items() if b],key=len)
print('distinct',len(seen),'bad in-process',len(badl))
n=0
for a in badl[:40]:
    o=subprocess.run([sys.executable,sys.argv[0],a],capture_output=True,text=True).stdout.strip()
    print(repr(a),'in-proc',seen[a],'fresh',o)
