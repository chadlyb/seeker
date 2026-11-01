import random, re, os, subprocess, sys, tempfile, base64
d=tempfile.mkdtemp(); os.chdir(d)
open('conf.py','w').write("project='x'\nextensions=[]\n")
R=random.Random(3)
T=['MyClass','OtherClass']
def t(depth=0):
    c=R.random()
    if depth>2 or c<.35: return R.choice(T)
    if c<.65: 
        k=[R.choice(['Color.RED','Color.BLUE','-1','-2','"x"']) for _ in range(R.randint(1,3))]
        return 'Literal[%s]'%', '.join(k)
    return R.choice(['Dict','Tuple','Union'])+'[%s]'%', '.join(t(depth+1) for _ in range(R.randint(1,3)))
L=['Doc\n===\n\n.. py:class:: MyClass\n\n.. py:class:: OtherClass\n\n']
exp=0
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 1500):
    a=t(); r=t()
    exp+=len(re.findall(r'MyClass|OtherClass',a+r))
    L.append('.. py:function:: f%d(a: %s) -> %s\n\n'%(i,a,r))
open('index.rst','w').write(''.join(L))
p=subprocess.run([sys.executable,'-m','sphinx','-q','-b','html','.','_b'],capture_output=True,text=True)
print('rc',p.returncode,p.stderr[-300:])
h=open('_b/index.html').read()
sigs=re.findall(r'<dt class="sig sig-object py" id="f\d+">.*?</dt>',h,re.S)
got=0; miss=[]
for s in sigs:
    txt=re.sub(r'<[^>]+>','',s)
    want=len(re.findall(r'MyClass|OtherClass',txt)); links=len(re.findall(r'href="#(MyClass|OtherClass)"',s))
    got+=links
    if links!=want: miss.append(txt.strip()[:160])
print('signatures',len(sigs),'expected links',exp,'got',got,'signatures with missing link',len(miss))
for m in miss[:6]: print(' ',m)
