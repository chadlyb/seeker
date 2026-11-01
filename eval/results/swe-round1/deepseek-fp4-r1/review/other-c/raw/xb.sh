python -m pytest -q -p no:cacheprovider --tb=short xarray/tests/test_merge.py 2>&1 | grep -E '^E ' | head -4
cat > /tmp/xb.py <<'P'
import xarray as xr, warnings
warnings.simplefilter('ignore')
c0=xr.DataArray([True,False],dims='t')
x=xr.DataArray([1,2],dims='t',coords={'t':('t',[0,1],{'who':'x.t'})},attrs={'who':'x'})
y=xr.DataArray([3,4],dims='t',coords={'t':('t',[0,1],{'who':'y.t'})},attrs={'who':'y'})
for k,f in {'cond no coords, x,y coords':lambda:xr.where(c0,x,y,keep_attrs=True),'cond no coords, x coords, scalar y':lambda:xr.where(c0,x,0,keep_attrs=True)}.items():
    try:
        r=f(); print(k,'->',r.attrs,{c:r[c].attrs for c in r.coords})
    except Exception as e: print(k,'-> EXC',type(e).__name__,e)
P
python /tmp/xb.py
