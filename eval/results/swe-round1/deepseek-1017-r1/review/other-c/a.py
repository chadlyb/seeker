from astropy.table import Table, Column
import astropy.units as u, numpy as np
from astropy.time import Time
from io import StringIO
from astropy.io import ascii
def w(t,**k):
    s=StringIO(); 
    try:
        t.write(s,format='html',**k); import re
        return re.findall(r'<td[^>]*>\s*(.*?)\s*</td>',s.getvalue())
    except Exception as e: return 'EXC %s %s'%(type(e).__name__,e)
t=Table([(1.23875234858e-24,3.2348748432e-15),(2,4)],names=('a','b'))
print('issue',w(t,formats={'a':lambda x:f'{x:.2e}'}))
print('user table mutated', t['a'].info.format)
t=Table([np.array([[1.23456,2.34567],[3.45678,4.56789]]),[1,2]],names=('m','b'))
print('multi formats str',w(t,formats={'m':'%.2f'}))
print('multi formats fn',w(t,formats={'m':lambda x:f'{x:.1f}'}))
t2=Table([np.array([[1.23456,2.34567],[3.45678,4.56789]])],names=('m')); t2['m'].format='.3f'
print('multi col.format',w(t2))
print('multi col.format nomulticol',w(t2,htmldict={'multicol':False}))
q=Table([np.array([[1.23456,2.34567],[3.45678,4.56789]])*u.m],names=['q'])
from astropy.table import QTable
q=QTable([np.array([[1.23456,2.34567],[3.45678,4.56789]])*u.m],names=['q'])
print('multi Quantity',w(q,formats={'q':'%.2f'}))
print('multi Quantity nofmt',w(q))
tt=Table([Time([[50000.,50001.],[50002.,50003.]],format='mjd')],names=['t'])
print('multi Time',w(tt))
print('multi Time fmt',w(tt,formats={'t':'%s'}))
sc=Table([np.array([['a','b'],['c','d']])],names=['s'])
print('multi str fmt',w(sc,formats={'s':'%3s'}))
m=Table(masked=True); m['x']=np.ma.array([[1.111,2.222],[3.333,4.444]],mask=[[0,1],[0,0]])
print('multi masked',w(m,formats={'x':'%.1f'}))
print('multi masked fill',w(m,formats={'x':'%.1f'},fill_values=[('--','N/A')]))
print('single fill',w(Table([np.ma.array([1.111,2.222],mask=[0,1])],names=['y']),formats={'y':'%.1f'},fill_values=[('--','N/A')]))
print('include_names',w(Table([[1.111],[2.222]],names=['a','b']),formats={'a':'%.1f'},include_names=['a']))
print('badfmt',w(Table([[1.111]],names=['a']),formats={'a':'%d %d'}))
print('multi badfmt',w(t,formats={'m':'%d %d'}))
print('missing fmt name',w(Table([[1.111]],names=['a']),formats={'zz':'%.1f'}))
