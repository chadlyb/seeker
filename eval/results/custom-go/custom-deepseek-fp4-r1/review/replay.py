import json,sys
s=json.load(open(sys.argv[1]))["steps"]
ctl=[];out=[]
for x in s:
    for c in x.get("tool_calls") or []:
        a=c.get("arguments") or {}
        k=a.get("keystrokes")
        if k is None: continue
        if k.startswith(("C-","M-")) or len(k)<=2 and not k.strip(): ctl.append(k); continue
        out.append(k if k.endswith("\n") else k+"\n")
open(sys.argv[2],"w").write("".join(out))
print("blocks",len(out),"control",ctl[:20])
