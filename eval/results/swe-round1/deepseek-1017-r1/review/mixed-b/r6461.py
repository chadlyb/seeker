import numpy as np, xarray as xr
c=xr.DataArray([True,False],dims='a',attrs={'attr':'cond'})
x=xr.DataArray([1,1],dims='a',attrs={'attr':'x'})
y=xr.DataArray([0,0],dims='a',attrs={'attr':'y'})
def t(n,f):
    try:
        print(n,'->',f().attrs)
    except Exception as e: print(n,'EXC',type(e).__name__,e)
K=dict(keep_attrs=True)
t('issue cond,1,0',lambda:xr.where(c,1,0,**K))
t('da,da,da',lambda:xr.where(c,x,y,**K))
t('da cond, scalar x, da y  (expect {})',lambda:xr.where(c,1,y,**K))
t('da cond, da x, scalar y (expect x)',lambda:xr.where(c,x,0,**K))
t('ndarray cond, da x, scalar y (expect x)',lambda:xr.where(np.array([True,False]),x,0,**K))
t('ndarray cond, da x, da y (expect x)',lambda:xr.where(np.array([True,False]),x,y,**K))
t('bool cond, da x, da y (expect x)',lambda:xr.where(True,x,y,**K))
t('ndarray cond, scalar x, da y (expect {})',lambda:xr.where(np.array([True,False]),1,y,**K))
t('ndarray x, da y (expect {})',lambda:xr.where(c,np.array([1,1]),y,**K))
with xr.set_options(keep_attrs=True):
    t('global keep_attrs, issue',lambda:xr.where(c,1,0))
ds=xr.Dataset({'v':x})
ds.attrs['g']='gx'
t('Dataset x global attrs: c,ds,0',lambda:xr.where(c,ds,0,**K))
t('Dataset x var attrs',lambda:xr.where(c,ds,0,**K).v)
# coords
xc=xr.DataArray([1,1],dims='a',coords={'a':xr.DataArray([0,1],dims='a',attrs={'c':'xcoord'})},attrs={'attr':'x'})
cn=xr.DataArray([True,False],dims='a')
r=None
try:
    r=xr.where(cn,xc,0,**K); print('coord only on x: var',r.attrs,'coord',r.a.attrs)
except Exception as e: print('coord only on x EXC',type(e).__name__,e)
cc=xr.DataArray([True,False],dims='a',coords={'a':xr.DataArray([0,1],dims='a',attrs={'c':'cond'})})
try:
    r=xr.where(cc,xc,0,**K); print('coord on cond and x: var',r.attrs,'coord',r.a.attrs)
except Exception as e: print('coord on both EXC',type(e).__name__,e)
