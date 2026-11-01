import random, warnings, gc
from sphinx.domains.python import _parse_annotation
from sphinx import addnodes
warnings.simplefilter('ignore')
class Cfg: python_use_unqualified_type_names=False
class Env:
    config=Cfg(); ref_context={}
env=Env()
R=random.Random(7)
def name(): return 'N'+''.join(R.choice('abcdefgh') for _ in range(R.randint(0,R.choice([3,3,10,40]))))
def lit():
    k=[]
    for _ in range(R.randint(1,5)):
        c=R.random()
        if c<.35: k.append('-%d'%R.randint(0,999))
        elif c<.7: k.append('.'.join(['L'+str(R.randint(0,99)) for _ in range(R.randint(2,4))]))
        elif c<.85: k.append(repr('s'*R.randint(0,30)))
        else: k.append('L%d'%R.randint(0,9))
    return 'Literal[%s]'%', '.join(k)
def typ(d=0):
    c=R.random()
    if d>3 or c<.3: return name()
    if c<.65: return lit()
    if c<.9: return 'G%s[%s]'%(name(),', '.join(typ(d+1) for _ in range(R.randint(1,4))))
    return 'Callable[[%s], %s]'%(', '.join(typ(d+1) for _ in range(R.randint(0,3))),typ(d+1))
keep=[];bad=0;tot=0;ex=[]
for i in range(60000):
    a=typ()
    if 'Literal[' not in a: continue
    tot+=1
    r=_parse_annotation(a,env)
    for n in r:
        if not isinstance(n,(addnodes.pending_xref,addnodes.desc_sig_punctuation)):
            t=n.astext()
            if t.startswith(('N','G')) or t=='Callable' or t=='Literal':
                bad+=1
                if len(ex)<8: ex.append((a,t))
    if i%3==0: keep.append(r[:2])
    if len(keep)>200: keep=keep[100:]
print('total',tot,'bad',bad)
for e in ex: print(e)
