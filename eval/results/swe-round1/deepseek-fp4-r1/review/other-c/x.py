import xarray as xr, numpy as np, warnings
warnings.simplefilter('ignore')
cond=xr.DataArray([True,False,True],dims='t',attrs={'who':'cond'})
x=xr.DataArray([1,2,3],dims='t',attrs={'who':'x'})
y=xr.DataArray([4,5,6],dims='t',attrs={'who':'y'})
vx=xr.Variable('t',[1,2,3],attrs={'who':'vx'}); vy=xr.Variable('t',[4,5,6],attrs={'who':'vy'})
dsx=xr.Dataset({'a':('t',[1,2,3],{'who':'x.a'})},attrs={'who':'dsx'})
dsy=xr.Dataset({'a':('t',[4,5,6],{'who':'y.a'})},attrs={'who':'dsy'})
dscond=xr.Dataset({'a':('t',[True,False,True],{'who':'cond.a'})},attrs={'who':'dscond'})
npc=np.array([True,False,True])
cases={
 'issue scalar x,y':lambda:xr.where(cond,1,0,keep_attrs=True),
 'x DA, y scalar':lambda:xr.where(cond,x,0,keep_attrs=True),
 'x scalar, y DA':lambda:xr.where(cond,1,y,keep_attrs=True),
 'all DA':lambda:xr.where(cond,x,y,keep_attrs=True),
 'np cond,DA,DA':lambda:xr.where(npc,x,y,keep_attrs=True),
 'np cond,DA,scalar':lambda:xr.where(npc,x,0,keep_attrs=True),
 'np cond,scalar,DA':lambda:xr.where(npc,0,y,keep_attrs=True),
 'DA cond, Variable x, DA y':lambda:xr.where(cond,vx,y,keep_attrs=True),
 'DA cond, np x, DA y':lambda:xr.where(cond,np.arange(3),y,keep_attrs=True),
 'Variable cond, Variable x, y scalar':lambda:xr.where(cond.variable,vx,0,keep_attrs=True),
 'Variable cond, DA x, DA y':lambda:xr.where(cond.variable,x,y,keep_attrs=True),
 'DA cond, ds x, ds y':lambda:xr.where(cond,dsx,dsy,keep_attrs=True),
 'DA cond, ds x, scalar':lambda:xr.where(cond,dsx,0,keep_attrs=True),
 'np cond, ds x, ds y':lambda:xr.where(npc,dsx,dsy,keep_attrs=True),
 'ds cond, ds x, ds y':lambda:xr.where(dscond,dsx,dsy,keep_attrs=True),
 'ds cond, DA x, ds y':lambda:xr.where(dscond,x,dsy,keep_attrs=True),
 'DA cond, scalar, ds y':lambda:xr.where(cond,0,dsy,keep_attrs=True),
}
def show(r):
    o={'attrs':r.attrs}
    if hasattr(r,'data_vars'): o['a.attrs']=r['a'].attrs
    return o
for k,f in cases.items():
    try: print(k,'->',show(f()))
    except Exception as e: print(k,'-> EXC',type(e).__name__,e)
cc=xr.DataArray([True,False],dims='t',coords={'t':('t',[0,1],{'who':'cond.t'})},attrs={'who':'cond'})
xc=xr.DataArray([1,2],dims='t',coords={'t':('t',[0,1],{'who':'x.t'}),'only_x':('t',[9,9],{'who':'x.only'})},attrs={'who':'x'})
yc=xr.DataArray([3,4],dims='t',coords={'t':('t',[0,1],{'who':'y.t'})},attrs={'who':'y'})
for k,f in {'coords all':lambda:xr.where(cc,xc,yc,keep_attrs=True),'coords scalar y':lambda:xr.where(cc,xc,0,keep_attrs=True),'coords scalar x':lambda:xr.where(cc,0,yc,keep_attrs=True)}.items():
    try:
        r=f(); print(k,'->',r.attrs,{c:r[c].attrs for c in r.coords})
    except Exception as e: print(k,'-> EXC',type(e).__name__,e)
with xr.set_options(keep_attrs=True):
    print('global option',xr.where(cond,1,0).attrs)
print('default no keep',xr.where(cond,x,y).attrs)
print('DA.where method',x.where(cond,0).attrs)
print('result attrs alias x.attrs?', xr.where(cond,x,0,keep_attrs=True).attrs is x.attrs)
