# HTML writer with formats: scalars, callables, multidim, masked, mixins, fill_values, raw_html.
import re
from io import StringIO
import numpy as np
from astropy.table import Table, MaskedColumn
from astropy.time import Time
import astropy.units as u
from astropy.io import ascii


def cells(s):
    return [re.findall(r'<td>(.*?)</td>', r, re.S) for r in re.findall(r'<tr>(.*?)</tr>', s, re.S)[1:]]


def t(label, tab, **kw):
    try:
        sp = StringIO()
        tab.write(sp, format='html', **kw)
        print(label, '=>', cells(sp.getvalue()))
    except Exception as e:
        print(label, '=> EXC', type(e).__name__, e)


a = Table([(1.23875234858e-24, 3.2348748432e-15), (2, 4)], names=('a', 'b'))
t('issue callable', a.copy(), formats={'a': lambda x: f'{x:.2e}'})
t('format str', a.copy(), formats={'a': '%.3f', 'b': '%03d'})
t('format new-style', a.copy(), formats={'a': '{:.1e}'})
t('unknown col', a.copy(), formats={'zzz': '%.3f'})
o = a.copy(); o['a'].format = '.1e'; t('col preset', o)
o = a.copy(); o['a'].format = '.1e'; t('col preset+override', o, formats={'a': '%.4e'}); print('   orig format kept:', o['a'].format)
o = a.copy(); t('table not mutated', o, formats={'a': '%.1f'}); print('   orig format:', o['a'].format)
m = Table({'v': np.array([[1.234, 2.345], [3.456, 4.567]]), 's': ['x', 'y']})
t('multidim fmt str', m.copy(), formats={'v': '%.1f'})
t('multidim callable', m.copy(), formats={'v': lambda x: f'[{x:.1f}]'})
t('multidim none', m.copy())
t('multidim multicol=False', m.copy(), htmldict={'multicol': False}, formats={'v': '%.1f'})
pre = m.copy(); pre['v'].format = '%.2f'; t('multidim preset', pre)
t('3d fmt', Table({'v': np.arange(8.).reshape(2, 2, 2)}), formats={'v': '%.1f'})
mk = Table([MaskedColumn([1.2345, 2.3456], mask=[True, False], name='a')])
t('masked fmt', mk.copy(), formats={'a': '%.1f'})
t('masked fill', mk.copy(), formats={'a': '%.1f'}, fill_values=[(ascii.masked, 'N/A')])
t('fill vals', a.copy(), formats={'b': '%03d'}, fill_values=[('002', 'two')])
mmd = Table([MaskedColumn([[1.111, 2.222], [3.333, 4.444]], mask=[[True, False], [False, False]], name='a')])
t('masked multidim fmt', mmd.copy(), formats={'a': '%.1f'})
t('masked multidim nofmt', mmd.copy())
t('quantity fmt', Table({'q': [1.2345, 2.3456] * u.m}), formats={'q': '%.1f'})
qm = Table({'q': np.array([[1.234, 2.345], [3.456, 4.567]]) * u.m})
t('quantity multidim fmt', qm, formats={'q': '%.1f'})
t('quantity multidim nofmt', qm)
tm = Table({'t': Time(['2020-01-01', '2021-01-01'])})
t('time fmt', tm, formats={'t': lambda x: str(x)[:4]})
t('time nofmt', tm)
tm2 = Table({'t': Time([['2020-01-01', '2021-01-01'], ['2022-01-01', '2023-01-01']])})
t('time multidim nofmt', tm2)
t('time multidim fmt', tm2, formats={'t': lambda x: str(x)[:4]})
t('str fmt', Table({'s': ['abc', 'de']}), formats={'s': '%5s'})
t('bytes', Table({'s': [b'abc', b'de']}), formats={'s': '%5s'})
t('raw html', Table({'h': ['<b>x</b>', 'y']}), htmldict={'raw_html_cols': ['h']}, formats={'h': lambda x: x.upper()})
tt = a.copy()
o = StringIO(); ascii.write(tt, o, format='html', formats={'a': '%.1e'}); print('ascii.write', cells(o.getvalue()))
o = StringIO(); ascii.write(tt, o, format='csv'); print('csv after', o.getvalue().split())
o = StringIO(); ascii.write(a.copy(), o, format='html', formats={'a': '%.1e'}, include_names=['a']); print('include_names', cells(o.getvalue()))
o = StringIO(); ascii.write(a.copy(), o, format='html', formats={'b': '%.1f'}, exclude_names=['b']); print('exclude', cells(o.getvalue()))
print('--- extra multidim and leak checks')
t('empty multidim', Table({'v': np.zeros((0, 2))}), formats={'v': '%.1f'})
t('int multidim', Table({'v': np.array([[1, 2], [3, 4]])}), formats={'v': '%03d'})
t('str multidim', Table({'v': np.array([['a', 'b'], ['c', 'd']])}), formats={'v': '%3s'})
t('bad fmt scalar', a.copy(), formats={'a': '%d %d'})
t('bad fmt multidim', m.copy(), formats={'v': '%d %d'})
t('fill multidim', Table({'v': np.array([[1, 2], [3, 4]])}), formats={'v': '%03d'}, fill_values=[('002', 'two')])
for fm in ('html', 'ascii.csv', 'ascii.rst'):
    tm = Table({'t': Time(['2020-01-01', '2021-01-01'])})
    o = StringIO()
    tm.write(o, format=fm, formats={'t': lambda x: str(x)[:4]})
    print('mixin leak after write', fm, 'info.format =', tm['t'].info.format)
    q = Table({'q': [1.2345, 2.3456] * u.m})
    o = StringIO()
    q.write(o, format=fm, formats={'q': '%.1f'})
    print('quantity leak after write', fm, 'info.format =', q['q'].info.format)
