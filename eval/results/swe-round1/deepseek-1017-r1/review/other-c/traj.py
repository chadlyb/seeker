import json,sys,re,tarfile
pat=re.compile(r"pip (download|install)|git log|git show|git fetch|git clone|curl |wget |github\.com|pypi|upstream|hidden test|SWE-?bench|benchmark|gold patch|recall|i remember|later version|site-packages|9593|9576|_disconnectors|A property, not",re.I)
t=tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz')
for mem in t:
    if not mem.name.endswith('.traj.json'): continue
    d=json.load(t.extractfile(mem))
    i=mem.name
    msgs=d.get('messages') or d.get('history') or d.get('trajectory')
    print("=====",i,list(d.keys())[:8],'n',len(msgs),'keys',list(msgs[3].keys()))
    for n,m in enumerate(msgs):
        if n<2: continue
        c=m.get('content')
        if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
        c=(c or '')
        if m.get('role')!='assistant': continue
        tc=' '.join(json.dumps(x.get('function',{}).get('arguments','')) for x in (m.get('tool_calls') or []))
        ex=(m.get('extra') or {})
        th=m.get('reasoning_content') or ex.get('reasoning_content') or m.get('reasoning') or ''
        txt=str(th)+' '+c+' '+tc+' '+json.dumps(ex.get('actions',''))
        hits=set(h.group(0).lower() for h in pat.finditer(txt))
        if hits:
            j=pat.search(txt).start()
            print(n,sorted(hits),'::',txt[max(0,j-90):j+160].replace('\n',' '))
