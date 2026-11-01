import json,sys,re,tarfile
t=tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz')
def txt(m):
    c=m.get('content')
    if isinstance(c,list): c=' '.join(x.get('text','') for x in c if isinstance(x,dict))
    return c or ''
for mem in t:
    if not mem.name.endswith('.traj.json'): continue
    d=json.load(t.extractfile(mem)); i=mem.name.split('/')[0]; ms=d['messages']
    if i.startswith('matplotlib'):
        print('MPL45',txt(ms[45])[500:1700].replace('\n',' '))
        print('MPL-end',txt(ms[-2])[:700].replace('\n',' '))
    if i.endswith('8621'):
        for n in range(33,len(ms)):
            if ms[n]['role']=='assistant': print('8621',n,txt(ms[n])[:600].replace('\n',' '))
    if i.endswith('9602'):
        print('9602-58',txt(ms[58])[500:1100].replace('\n',' '))
    if i.endswith('7490'):
        print('7490-end',txt(ms[-2])[:900].replace('\n',' '))
    print(i,'exit',d.get('info',{}).get('exit_status'),'n',len(ms))
