import json,sys
def load(p):
    r=[]
    for l in open(p,errors='replace'):
        try:e=json.loads(l)
        except:continue
        if e.get('event')=='request' and e['prompt_tokens']>200 and e['output_tokens']>=50:r.append(e)
    return r
B=[(0,10000),(10000,20000),(20000,40000),(40000,200000)]
runs=[('base(fp4-go+easy)',load('/tmp/server-eval-fp4-go.log')+load('/tmp/server-eval-fp4-go-easy.log')),
      ('spec-r1',load('logs/server-eval-spec.log')),
      ('spec-r2',load('logs/server-eval-spec-r2.log')),
      ('nodspark-r1',load('logs/server-eval-nodspark-r1.log')),
      ('spec-hard-r1',load('logs/server-eval-spec-hard-r1.log'))]
print('run'.ljust(20),' '.join(f'{a//1000}-{b//1000}K'.rjust(14) for a,b in B),'   all')
for n,r in runs:
    cells=[]
    for a,b in B:
        s=[x for x in r if a<=x['prompt_tokens']<b]
        o=sum(x['output_tokens'] for x in s);d=sum(x['decode_s'] for x in s)
        cells.append(f'{o/max(d,1e-9):5.2f} (n={len(s):3})' if s else '      -       ')
    o=sum(x['output_tokens'] for x in r);d=sum(x['decode_s'] for x in r)
    tr=[x for x in r if x['finish']=='length']
    print(n.ljust(20),' '.join(c.rjust(14) for c in cells),f'{o/d:6.2f}  trunc={len(tr)} ({sum(x["decode_s"] for x in tr)/60:.1f} min) prefill={sum(x["prefill_s"] for x in r)/60:.1f} min')
