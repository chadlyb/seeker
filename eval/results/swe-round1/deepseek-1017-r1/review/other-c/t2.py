import json,sys,re,tarfile
W={'matplotlib__matplotlib-25311':[18,19,38,39,40,45,53,81],'pytest-dev__pytest-7490':[14,15,16,49,50,51,52,53,57,89],'sphinx-doc__sphinx-8621':[12,13,26,27,30,32],'sphinx-doc__sphinx-9602':[26,27,32,33,54,55,56,57,58,59],'sympy__sympy-12096':[66,67,100],'astropy__astropy-13453':[54,55]}
t=tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz')
for mem in t:
    if not mem.name.endswith('.traj.json'): continue
    d=json.load(t.extractfile(mem)); i=mem.name.split('/')[0]
    if i not in W: continue
    msgs=d['messages']
    print('=====',i)
    for n in W[i]:
        m=msgs[n]; c=m.get('content')
        if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
        c=c or ''
        ex=m.get('extra') or {}
        acts=ex.get('actions') or m.get('tool_calls') or ''
        L=900 if m['role']=='assistant' else 450
        print('--',n,m['role'],c[:L].replace('\n',' '),' ACT:',json.dumps(acts)[:350] if m['role']=='assistant' else '')
