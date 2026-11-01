import json,sys
d=json.load(sys.stdin)
A=int(sys.argv[1]);B=int(sys.argv[2])
i=d.get('info',{})
print(i.get('exit_status'),i.get('model_stats'))
m=d['messages']
print('msgs',len(m))
for n,s in enumerate(m):
    r=s.get('role');c=s.get('content')
    if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
    c=c or ''
    ex=s.get('extra',{}) or {}
    ac=ex.get('actions') or s.get('tool_calls')
    rc=s.get('reasoning_content') or ex.get('reasoning_content') or ''
    if n<2: continue
    L=A if r=='assistant' else B
    print(f"[{n}] {r}: {rc[:A]!r} | {c[:L]!r}" + (f" ACT={str(ac)[:400]}" if ac else ''))
